import { useEffect, useState } from 'react';
import { DropdownMenu, SparkleIcon, SplitButton, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { useQuery, useQueryClient } from '@databricks/web-shared/query-client';
import { getLocalStorageItem, setLocalStorageItem } from '../../../shared/web-shared/hooks/useLocalStorage';
import { useActiveWorkspace } from '../../../workspaces/utils/WorkspaceUtils';
import Utils from '../../../common/utils/Utils';
import { type DetectionRunRow, formatDetectionRunStatus, isDetectionRunSettled } from './detectionRunHistory';
import { IssueDetectionRunDetailsModal } from './IssueDetectionRunDetailsModal';
import { useIssueDetectionRunHistory } from './useIssueDetectionRunHistory';

export const IssueDetectionRunControl = ({
  experimentId,
  onStart,
  isStarting = false,
  primary = false,
}: {
  experimentId: string;
  onStart?: () => void | Promise<unknown>;
  isStarting?: boolean;
  primary?: boolean;
}) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const workspace = useActiveWorkspace();
  const history = useIssueDetectionRunHistory(experimentId);
  const storageKey = `mlflow.issueDetection.historyViewedAt.${workspace ?? ''}.${experimentId}`;
  const client = useQueryClient();
  const viewedKey = ['ISSUE_DETECTION_HISTORY_VIEWED', workspace, experimentId];
  const readViewedAt = () => {
    const saved = getLocalStorageItem(storageKey, 1, true, Date.now());
    return Number.isSafeInteger(saved) && saved > 0 ? saved : Date.now();
  };
  const { data: lastViewedAt = Date.now() } = useQuery({
    queryKey: viewedKey,
    queryFn: readViewedAt,
    initialData: readViewedAt,
    enabled: false,
    staleTime: Infinity,
  });
  const [highlightSince, setHighlightSince] = useState<number>();
  const [open, setOpen] = useState(false);
  const [starting, setStarting] = useState(false);
  const [selected, setSelected] = useState<DetectionRunRow>();
  useEffect(() => {
    setOpen(false);
    setSelected(undefined);
    setHighlightSince(undefined);
  }, [storageKey]);
  useEffect(() => {
    setLocalStorageItem(storageKey, 1, true, lastViewedAt);
  }, [storageKey, lastViewedAt]);
  const markViewed = () => {
    client.setQueryData(viewedKey, Date.now());
  };
  const onOpenChange = (next: boolean) => {
    if (next && !open) {
      setHighlightSince(lastViewedAt);
      void history.refetch({ refetchPage: (_page, index) => index === 0 });
    } else if (!next) setHighlightSince(undefined);
    markViewed();
    setOpen(next);
  };
  const hasUnread = history.runs.some(
    (run) => isDetectionRunSettled(run.status) && (run.endedAtMs ?? 0) > lastViewedAt,
  );
  const busy = isStarting || starting;
  const start = async () => {
    if (!onStart || busy) return;
    setStarting(true);
    try {
      await onStart();
    } catch (error) {
      Utils.logErrorAndNotifyUser(error instanceof Error ? error.message : String(error));
    } finally {
      setStarting(false);
    }
  };
  const label = busy
    ? intl.formatMessage({
        defaultMessage: 'Starting detection…',
        description: 'Issue detection control > Starting label',
      })
    : history.activeCount
      ? intl.formatMessage(
          {
            defaultMessage: 'Issue detection running ({count})',
            description: 'Issue detection control > Active run count',
          },
          { count: history.activeCount },
        )
      : onStart
        ? intl.formatMessage({
            defaultMessage: 'Detect issues',
            description: 'Issue detection control > Start detection label',
          })
        : intl.formatMessage({
            defaultMessage: 'Detection history',
            description: 'Issue detection control > History without launch permission',
          });
  return (
    <>
      <div css={{ display: 'inline-flex', position: 'relative' }}>
        <SplitButton
          componentId="mlflow.issue-detection.run-control"
          type={primary ? 'primary' : 'default'}
          leftButtonIcon={<SparkleIcon color={primary ? undefined : 'ai'} />}
          disabled={busy}
          aria-label={
            hasUnread
              ? intl.formatMessage(
                  {
                    defaultMessage: '{label}; new detection updates',
                    description: 'Issue detection control > Unread updates',
                  },
                  { label },
                )
              : label
          }
          onClick={() => {
            if (history.activeCount || hasUnread || !onStart) onOpenChange(true);
            else void start();
          }}
          menuButtonLabel={intl.formatMessage({
            defaultMessage: 'Show detection history',
            description: 'Issue detection control > History menu button',
          })}
          dropdownMenuRootProps={{ open, onOpenChange }}
          menu={
            <DropdownMenu.Content align="end" css={{ minWidth: 288, maxHeight: 360, overflowY: 'auto' }}>
              {onStart && (
                <>
                  <DropdownMenu.Item
                    componentId="mlflow.issue-detection.history.start"
                    disabled={busy}
                    onClick={() => void start()}
                  >
                    <FormattedMessage
                      defaultMessage="Start new detection"
                      description="Issue detection history > Start action"
                    />
                  </DropdownMenu.Item>
                  <DropdownMenu.Separator />
                </>
              )}
              {history.isLoading && (
                <div css={{ padding: theme.spacing.sm }}>
                  <Typography.Text color="secondary">
                    <FormattedMessage
                      defaultMessage="Loading runs…"
                      description="Issue detection history > Loading state"
                    />
                  </Typography.Text>
                </div>
              )}
              {history.error && (
                <div css={{ padding: theme.spacing.sm }}>
                  <Typography.Text color="error">
                    <FormattedMessage
                      defaultMessage="Could not load detection status."
                      description="Issue detection history > Read error"
                    />
                  </Typography.Text>
                </div>
              )}
              {!history.isLoading && !history.error && !history.runs.length && (
                <div css={{ padding: theme.spacing.sm }}>
                  <Typography.Text color="secondary">
                    <FormattedMessage
                      defaultMessage="No detection runs yet"
                      description="Issue detection history > Empty state"
                    />
                  </Typography.Text>
                </div>
              )}
              {history.runs.map((run) => (
                <DropdownMenu.Item
                  key={run.runId}
                  componentId="mlflow.issue-detection.history.run"
                  onClick={() => {
                    setSelected(run);
                    onOpenChange(false);
                  }}
                >
                  <div
                    css={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: theme.spacing.sm,
                      width: '100%',
                      backgroundColor:
                        highlightSince !== undefined &&
                        isDetectionRunSettled(run.status) &&
                        (run.endedAtMs ?? 0) > highlightSince
                          ? theme.colors.backgroundSuccess
                          : undefined,
                    }}
                  >
                    <span
                      aria-hidden
                      css={{
                        width: 8,
                        height: 8,
                        borderRadius: '50%',
                        flexShrink: 0,
                        backgroundColor: run.statusUnavailable
                          ? theme.colors.textValidationWarning
                          : run.status === 'FINISHED'
                            ? theme.colors.textValidationSuccess
                            : run.status === 'FAILED'
                              ? theme.colors.textValidationDanger
                              : run.status === 'KILLED'
                                ? theme.colors.textSecondary
                                : theme.colors.actionPrimaryBackgroundDefault,
                      }}
                    />
                    <Typography.Text size="sm">
                      {intl.formatDate(run.createdAtMs, {
                        month: 'short',
                        day: 'numeric',
                        hour: 'numeric',
                        minute: '2-digit',
                      })}
                    </Typography.Text>
                    <Typography.Text size="sm" color="secondary" css={{ marginLeft: 'auto' }}>
                      {formatDetectionRunStatus(run.statusUnavailable ? '' : run.status, intl)}
                    </Typography.Text>
                  </div>
                </DropdownMenu.Item>
              ))}
              {history.hasNextPage && (
                <DropdownMenu.Item
                  componentId="mlflow.issue-detection.history.load-more"
                  disabled={history.isFetchingNextPage}
                  onSelect={(event) => {
                    event.preventDefault();
                    void history.fetchNextPage();
                  }}
                >
                  <FormattedMessage
                    defaultMessage="{loading, select, true {Loading older runs…} other {Load older runs}}"
                    description="Issue detection history > Pagination"
                    values={{ loading: String(history.isFetchingNextPage) }}
                  />
                </DropdownMenu.Item>
              )}
            </DropdownMenu.Content>
          }
        >
          <span role="status">{label}</span>
        </SplitButton>
        {hasUnread && (
          <span
            aria-hidden
            css={{
              position: 'absolute',
              top: -2,
              right: 4,
              width: 8,
              height: 8,
              borderRadius: '50%',
              backgroundColor: theme.colors.actionPrimaryBackgroundDefault,
              pointerEvents: 'none',
            }}
          />
        )}
      </div>
      {selected && (
        <IssueDetectionRunDetailsModal
          experimentId={experimentId}
          run={history.runs.find((run) => run.runId === selected.runId) ?? selected}
          error={history.error}
          onClose={() => setSelected(undefined)}
          onRefresh={() => history.refetch()}
        />
      )}
    </>
  );
};
