import { Button, Typography } from '@databricks/design-system';
import { useMutation, useQueryClient } from '@databricks/web-shared/query-client';
import { NetworkRequestError } from '@databricks/web-shared/errors';
import { FormattedMessage } from 'react-intl';
import { v5 } from 'uuid';

import { fetchAPI, fetchOrFail, getAjaxUrl } from '../../common/utils/FetchUtils';
import { createAssessment, type CreateAssessmentV3Response } from '../../shared/web-shared/model-trace-explorer/api';
import { INTERNAL_ASSESSMENT_TRACE_ANALYSIS } from '../../shared/web-shared/model-trace-explorer/constants';
import { useModelTraceExplorerUpdateTraceContext } from '../../shared/web-shared/model-trace-explorer/contexts/UpdateTraceContext';
import { invalidateMlflowSearchTracesCache } from '../../shared/web-shared/model-trace-explorer/hooks/invalidateMlflowSearchTracesCache';
import { isIssueReferenceAssessment } from '../../shared/web-shared/model-trace-explorer/IssueAssessmentUtils';
import type {
  Assessment,
  IssueReferenceAssessment,
} from '../../shared/web-shared/model-trace-explorer/ModelTrace.types';
import { FETCH_TRACE_INFO_QUERY_KEY } from '../../shared/web-shared/model-trace-explorer/ModelTraceExplorer.utils';
import { getIssueDetailsHref } from '../../shared/web-shared/model-trace-explorer/ModelTraceExplorerIssueBanner';
import { Link } from '../../shared/web-shared/model-trace-explorer/RoutingUtils';
import { getActiveWorkspace, useActiveWorkspace } from '../../workspaces/utils/WorkspaceUtils';
import { useServerInfo } from '../hooks/useServerInfo';
import { getIssue } from './run-page/hooks/useGetIssueQuery';
import { SEARCH_ISSUES_QUERY_KEY } from './run-page/hooks/useSearchIssuesQuery';

const UUID_URL_NAMESPACE = '6ba7b811-9dad-11d1-80b4-00c04fd430c8';

export function TraceFindingIssueAction({
  experimentId,
  traceId,
  spanId,
  description,
  assessments,
}: {
  experimentId: string;
  traceId: string;
  spanId: string;
  description: string;
  assessments?: Assessment[];
}) {
  const workspace = useActiveWorkspace();
  const { data: serverInfo } = useServerInfo();
  const queryClient = useQueryClient();
  const { invalidateTraceQuery } = useModelTraceExplorerUpdateTraceContext();
  // A retry after either write must use the same IDs, even after reloading the trace.
  const id = v5(
    JSON.stringify([INTERNAL_ASSESSMENT_TRACE_ANALYSIS, experimentId, traceId, spanId, description]),
    UUID_URL_NAMESPACE,
  ).replace(/-/g, '');
  const issueId = `iss-${id}`;
  const assessmentId = `a-${id}`;
  const trackedIssue = assessments?.find(
    (assessment) =>
      assessment.valid !== false &&
      assessment.span_id === spanId &&
      isIssueReferenceAssessment(assessment) &&
      (assessment.assessment_name === issueId ||
        // Older references used the workspace in the ID. Keep opening the Issue they saved.
        (assessment.source.source_type === 'CODE' &&
          assessment.source.source_id === INTERNAL_ASSESSMENT_TRACE_ANALYSIS &&
          assessment.rationale === description)),
  );
  const name = Array.from(description).slice(0, 250).join('');
  const track = useMutation({
    mutationFn: async () => {
      if (getActiveWorkspace() !== workspace) {
        throw new Error('The active workspace changed before creating the issue.');
      }
      let issueName = name;
      try {
        await fetchOrFail(getAjaxUrl('ajax-api/3.0/mlflow/issues'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ issue_id: issueId, experiment_id: experimentId, name, description }),
        });
      } catch (error) {
        if (!(error instanceof NetworkRequestError)) {
          throw error;
        }
        const body = await error.response?.json().catch(() => undefined);
        if (body?.error_code !== 'RESOURCE_ALREADY_EXISTS' || getActiveWorkspace() !== workspace) {
          throw error;
        }
        const issue = await getIssue(issueId);
        if (issue?.experiment_id !== experimentId) {
          throw error;
        }
        issueName = issue.name;
      }
      if (getActiveWorkspace() !== workspace) {
        throw new Error('The active workspace changed before saving issue evidence.');
      }
      const assessment: Omit<IssueReferenceAssessment, 'create_time' | 'last_update_time'> = {
        assessment_id: assessmentId,
        assessment_name: issueId,
        trace_id: traceId,
        span_id: spanId,
        source: { source_type: 'CODE', source_id: INTERNAL_ASSESSMENT_TRACE_ANALYSIS },
        issue: { issue_name: issueName },
        rationale: description,
      };
      try {
        await createAssessment({ payload: { assessment } });
      } catch (error) {
        if (getActiveWorkspace() !== workspace) {
          throw error;
        }
        // The store can reject a duplicate ID after another request saved the same evidence.
        const saved: CreateAssessmentV3Response | undefined = await fetchAPI(
          getAjaxUrl(`ajax-api/3.0/mlflow/traces/${encodeURIComponent(traceId)}/assessments/${assessmentId}`),
        ).catch(() => undefined);
        if (
          !saved?.assessment ||
          saved.assessment.valid === false ||
          saved.assessment.assessment_name !== issueId ||
          saved.assessment.span_id !== spanId ||
          !isIssueReferenceAssessment(saved.assessment)
        ) {
          throw error;
        }
      }
    },
    onSuccess: () => {
      invalidateTraceQuery?.(traceId);
      queryClient.invalidateQueries({ queryKey: [FETCH_TRACE_INFO_QUERY_KEY, traceId] });
      queryClient.invalidateQueries({ queryKey: [SEARCH_ISSUES_QUERY_KEY] });
      invalidateMlflowSearchTracesCache({ queryClient });
    },
  });

  if (serverInfo?.store_type !== 'SqlStore') {
    return null;
  }
  return trackedIssue || track.isSuccess ? (
    <Link
      componentId="mlflow.trace-analysis.view-issue"
      to={getIssueDetailsHref(experimentId, { id: trackedIssue?.assessment_name ?? issueId, name })}
    >
      <FormattedMessage defaultMessage="View issue" description="Link to an Issue tracked from an AI trace finding" />
    </Link>
  ) : (
    <>
      <Button
        componentId="mlflow.trace-analysis.track-issue"
        size="small"
        loading={track.isLoading}
        onClick={() => track.mutate()}
      >
        <FormattedMessage defaultMessage="Track issue" description="Create an Issue from an AI trace finding" />
      </Button>
      {track.isError && (
        <div role="alert">
          <Typography.Text color="error">
            <FormattedMessage
              defaultMessage="Could not track this issue. Try again."
              description="Error saving an AI trace finding as an Issue"
            />
          </Typography.Text>
        </div>
      )}
    </>
  );
}
