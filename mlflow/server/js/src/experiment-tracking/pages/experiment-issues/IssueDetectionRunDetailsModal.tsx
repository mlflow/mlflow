import { Modal, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { useQueryClient } from '@databricks/web-shared/query-client';
import { Link, useLocation } from '../../../common/utils/RoutingUtils';
import { useActiveWorkspace } from '../../../workspaces/utils/WorkspaceUtils';
import { ExperimentPageTabName, SELECTED_ISSUE_ID_PARAM } from '../../constants';
import { useCancelJob } from '../../components/run-page/hooks/useCancelJob';
import { FETCH_JOB_STATUS_QUERY_KEY } from '../../components/run-page/hooks/useFetchJobStatus';
import Routes from '../../routes';
import { CancelIssueDetectionButton } from './CancelIssueDetectionButton';
import { LATEST_ISSUE_DETECTION_QUERY_KEY } from './useIssueDetection';
import { type DetectionRunRow, formatDetectionRunStatus, isDetectionRunSettled } from './detectionRunHistory';

export const IssueDetectionRunDetailsModal = ({
  experimentId,
  run,
  error,
  onClose,
  onRefresh,
}: {
  experimentId: string;
  run: DetectionRunRow & { statusUnavailable?: boolean };
  error: Error | null;
  onClose: () => void;
  onRefresh: () => Promise<unknown>;
}) => {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  const { search } = useLocation();
  const { cancelJobAsync } = useCancelJob();
  const client = useQueryClient();
  const workspace = useActiveWorkspace();
  const active = !isDetectionRunSettled(run.status);
  const params = new URLSearchParams(search);
  params.delete(SELECTED_ISSUE_ID_PARAM);
  const elapsed = Math.max(0, (active ? Date.now() : (run.endedAtMs ?? run.createdAtMs)) - run.createdAtMs);
  const date = (time: number) =>
    intl.formatDate(time, {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
      hour: 'numeric',
      minute: '2-digit',
    });
  return (
    <Modal
      componentId="mlflow.issue-detection.run-details"
      visible
      title={
        <FormattedMessage defaultMessage="Detection run" description="Issue detection run details > Modal title" />
      }
      footer={null}
      onCancel={onClose}
    >
      <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.md }}>
        <dl
          css={{
            display: 'grid',
            gridTemplateColumns: 'auto 1fr',
            gap: theme.spacing.sm,
            margin: 0,
            '& dd': { margin: 0 },
          }}
        >
          <dt>
            <FormattedMessage defaultMessage="Status" description="Issue detection run details > Status label" />
          </dt>
          <dd>{formatDetectionRunStatus(run.statusUnavailable ? '' : run.status, intl)}</dd>
          <dt>
            <FormattedMessage defaultMessage="Started" description="Issue detection run details > Start time label" />
          </dt>
          <dd>{date(run.createdAtMs)}</dd>
          {!active && run.endedAtMs !== undefined && (
            <>
              <dt>
                <FormattedMessage
                  defaultMessage="Ended at"
                  description="Issue detection run details > End time label"
                />
              </dt>
              <dd>{date(run.endedAtMs)}</dd>
            </>
          )}
          <dt>
            <FormattedMessage defaultMessage="Duration" description="Issue detection run details > Duration label" />
          </dt>
          <dd>
            {!active && run.endedAtMs === undefined
              ? '—'
              : intl.formatMessage(
                  {
                    defaultMessage: '{minutes} min {seconds} sec',
                    description: 'Issue detection run details > Elapsed time',
                  },
                  { minutes: Math.floor(elapsed / 60_000), seconds: Math.floor((elapsed % 60_000) / 1000) },
                )}
          </dd>
        </dl>
        {(error || run.statusUnavailable) && (
          <Typography.Text color="error">
            <FormattedMessage
              defaultMessage="Could not load detection status."
              description="Issue detection run details > Status read error"
            />
          </Typography.Text>
        )}
        {run.error && <Typography.Text color="error">{run.error}</Typography.Text>}
        {active && (
          <Typography.Text color="secondary">
            <FormattedMessage
              defaultMessage="Analysis can take 15–20 minutes. You can close this page."
              description="Issue detection run details > Background analysis guidance"
            />
          </Typography.Text>
        )}
        <Link
          componentId="mlflow.issue-detection.run-details.issues"
          to={{
            pathname: Routes.getExperimentPageTabRoute(experimentId, ExperimentPageTabName.Issues),
            search: params.toString(),
          }}
          onClick={onClose}
        >
          <FormattedMessage
            defaultMessage="View detected issues →"
            description="Issue detection run details > Link to experiment issues"
          />
        </Link>
        {active && run.jobId && (
          <CancelIssueDetectionButton
            componentId="mlflow.issue-detection.run-details.cancel"
            onCancel={async () => {
              try {
                await cancelJobAsync({ jobId: run.jobId as string, runUuid: run.runId });
              } finally {
                await Promise.all([
                  onRefresh(),
                  client.invalidateQueries([FETCH_JOB_STATUS_QUERY_KEY, run.jobId]),
                  client.invalidateQueries([LATEST_ISSUE_DETECTION_QUERY_KEY, workspace, experimentId]),
                ]);
              }
            }}
          />
        )}
      </div>
    </Modal>
  );
};
