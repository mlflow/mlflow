import { useState } from 'react';

import {
  ArrowDownIcon,
  ArrowUpIcon,
  Button,
  GearIcon,
  PlusIcon,
  SegmentedControlButton,
  SegmentedControlGroup,
  TableFilterInput,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { useQueries } from '@databricks/web-shared/query-client';
import { FormattedMessage, useIntl } from 'react-intl';

import { useIsAuthAvailable } from '../../../account/hooks';
import { buildReviewQueueItemsQuery } from './hooks/useListReviewQueueItemsQuery';
import { MY_REVIEWS_QUEUE_ID } from './hooks/useReviewQueueSearchParams';
import { displayUser } from './hooks/useReviewer';
import { canInspectQueue, isQueueMember, isQueueOwner, isReviewItemAvailable, sameUser } from './queuePermissions';
import type { ReviewQueueItem, ReviewQueue } from './types';

const CID = 'mlflow.experiment-review-queue.sidebar';

// Fixed widths so the owner and "To do" columns line up across rows.
const OWNER_COL_WIDTH = 120;
const COUNT_COL_WIDTH = 48;

type SortKey = 'name' | 'owner' | 'todo';
type SortDir = 'asc' | 'desc';

const SortHeader = ({
  label,
  active,
  dir,
  width,
  align,
  onClick,
}: {
  label: React.ReactNode;
  active: boolean;
  dir: SortDir;
  /** Fixed pixel width; omit to flex-fill the remaining space. */
  width?: number;
  align: 'left' | 'right';
  onClick: () => void;
}) => {
  return (
    <div
      role="button"
      tabIndex={0}
      onClick={onClick}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onClick();
        }
      }}
      css={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: align === 'right' ? 'flex-end' : 'flex-start',
        gap: 'var(--db-space-1)',
        cursor: 'pointer',
        ...(width != null ? { width, flexShrink: 0 } : { flex: 1, minWidth: 0 }),
      }}
    >
      <Typography.Text size="sm" color="secondary" bold ellipsis>
        {label}
      </Typography.Text>
      {active && (dir === 'asc' ? <ArrowUpIcon /> : <ArrowDownIcon />)}
    </div>
  );
};

const QueueRow = ({
  label,
  owner,
  showOwner,
  pending,
  inspectable,
  selected,
  onSelect,
}: {
  label: string;
  owner: string;
  showOwner: boolean;
  /** Count of still-to-review traces; `undefined` while loading or not inspectable. */
  pending: number | undefined;
  inspectable: boolean;
  selected: boolean;
  onSelect: () => void;
}) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();

  const noAccessHint = intl.formatMessage({
    defaultMessage: "You don't have access to this queue.",
    description: 'Review queue sidebar: tooltip for a queue the reviewer cannot open',
  });

  return (
    <div
      {...(inspectable
        ? {
            role: 'button',
            tabIndex: 0,
            onClick: onSelect,
            onKeyDown: (e: React.KeyboardEvent) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                onSelect();
              }
            },
          }
        : { 'aria-disabled': true, title: noAccessHint })}
      css={{
        display: 'flex',
        alignItems: 'center',
        gap: 'var(--db-space-2)',
        padding: 'var(--db-space-1) var(--db-space-2)',
        borderRadius: 'var(--db-shape-container-small)',
        cursor: inspectable ? 'pointer' : 'default',
        // Greyed when not inspectable: listed but not openable (server detail-tier gate).
        opacity: inspectable ? 1 : 0.5,
        backgroundColor: selected ? theme.colors.actionDefaultBackgroundPress : undefined,
        '&:hover': inspectable
          ? { backgroundColor: selected ? undefined : 'var(--db-accent-surface-subtle)' }
          : undefined,
      }}
    >
      <Typography.Text bold={selected} ellipsis css={{ flex: 1, minWidth: 0 }}>
        {label}
      </Typography.Text>
      {showOwner && (
        <Typography.Text color="secondary" ellipsis css={{ width: OWNER_COL_WIDTH, flexShrink: 0 }}>
          {owner}
        </Typography.Text>
      )}
      <Typography.Text color="secondary" css={{ width: COUNT_COL_WIDTH, flexShrink: 0, textAlign: 'right' }}>
        {/* Blank for zero, while loading, and for non-inspectable queues. */}
        {pending ? pending : ''}
      </Typography.Text>
    </div>
  );
};

/**
 * Left panel of the Review tab: a flat, sortable list of the reviewer's visible
 * queues with each queue's owner and to-do count. Visibility is decided
 * server-side; queues that can't be opened are greyed (the detail-tier gate), and
 * the "My queues" filter narrows to owned queues. Per-queue actions live in the
 * right pane, not here.
 */
export const ReviewQueueSidebar = ({
  queues,
  selectedQueueId,
  search,
  onSearchChange,
  canManage,
  canEdit,
  canCreateQueue,
  reviewer,
  onSelect,
  myReviewsSelected = false,
  onSelectMyReviews,
  onNewQueue,
  onManageQuestions,
}: {
  queues: ReviewQueue[];
  selectedQueueId: string | undefined;
  search: string;
  onSearchChange: (value: string) => void;
  canManage: boolean;
  canEdit: boolean;
  canCreateQueue: boolean;
  reviewer: string;
  onSelect: (queueId: string) => void;
  myReviewsSelected?: boolean;
  onSelectMyReviews?: () => void;
  onNewQueue: () => void;
  onManageQuestions: () => void;
}) => {
  const intl = useIntl();
  const authAvailable = useIsAuthAvailable();
  const [sortKey, setSortKey] = useState<SortKey>('name');
  const [sortDir, setSortDir] = useState<SortDir>('asc');
  const [mineOnly, setMineOnly] = useState(false);
  const searchTerm = search.trim().toLowerCase();
  const searchLabel = intl.formatMessage({
    defaultMessage: 'Search queues',
    description: 'Search field for review queue names, owners, and reviewers',
  });

  // Owner is only meaningful on an auth server; the filter only helps users who
  // can see queues they don't own (i.e. editors).
  const showOwner = authAvailable;
  const showFilter = authAvailable && canEdit;

  const inspectable = (q: ReviewQueue) => canInspectQueue(q, reviewer, canManage, canEdit);

  // One pending-count fetch per inspectable queue (shares the right pane's cache).
  // Non-inspectable queues are skipped (their item list would 403) and show blank.
  const traceQueries = useQueries({
    queries: queues.map((q) => ({
      ...buildReviewQueueItemsQuery({ queueId: q.queue_id }),
      enabled: Boolean(q.queue_id) && inspectable(q),
    })),
  });
  const pendingByQueueId = new Map<string, number>();
  const personalPendingByQueueId = new Map<string, number>();
  queues.forEach((q, idx) => {
    const result = traceQueries[idx];
    if (result && !result.isLoading && result.data) {
      const items = (result.data.items ?? []) as ReviewQueueItem[];
      const pending = items.filter((item) => item.status === 'PENDING');
      pendingByQueueId.set(q.queue_id, pending.length);
      personalPendingByQueueId.set(
        q.queue_id,
        pending.filter((item) => isReviewItemAvailable(item, reviewer, authAvailable)).length,
      );
    }
  });

  const ownsUserQueue = queues.some((queue) => queue.queue_type === 'USER' && sameUser(queue.name, reviewer));
  const personalQueues = ownsUserQueue
    ? []
    : queues.filter((queue) => queue.queue_type === 'CUSTOM' && isQueueMember(queue, reviewer));
  const virtualPersonalQueue: ReviewQueue | undefined = personalQueues.length
    ? {
        queue_id: MY_REVIEWS_QUEUE_ID,
        experiment_id: personalQueues[0].experiment_id,
        name: reviewer,
        queue_type: 'USER',
        created_by: reviewer,
        users: [reviewer],
        creation_time_ms: 0,
        last_update_time_ms: Math.max(...personalQueues.map((queue) => queue.last_update_time_ms)),
      }
    : undefined;
  const personalPending = personalQueues.map((queue) => personalPendingByQueueId.get(queue.queue_id));
  if (virtualPersonalQueue && personalPending.every((count) => count !== undefined)) {
    pendingByQueueId.set(
      MY_REVIEWS_QUEUE_ID,
      personalPending.reduce<number>((sum, count) => sum + (count ?? 0), 0),
    );
  }

  const labelOf = (q: ReviewQueue) => (q.queue_type === 'USER' ? displayUser(q.name, intl) : q.name);
  const ownerOf = (q: ReviewQueue) => q.created_by ?? '';

  const toggleSort = (key: SortKey) => {
    if (key === sortKey) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortKey(key);
      setSortDir('asc');
    }
  };

  const dirMul = sortDir === 'asc' ? 1 : -1;
  const byLabel = (a: ReviewQueue, b: ReviewQueue) =>
    labelOf(a).localeCompare(labelOf(b), undefined, { sensitivity: 'base' });
  const compare = (a: ReviewQueue, b: ReviewQueue): number => {
    if (sortKey === 'todo') {
      const pa = pendingByQueueId.get(a.queue_id);
      const pb = pendingByQueueId.get(b.queue_id);
      // Unknown counts (loading or not inspectable) always sort last.
      if (pa == null && pb == null) return byLabel(a, b);
      if (pa == null) return 1;
      if (pb == null) return -1;
      return pa !== pb ? dirMul * (pa - pb) : byLabel(a, b);
    }
    const va = sortKey === 'owner' ? ownerOf(a) : labelOf(a);
    const vb = sortKey === 'owner' ? ownerOf(b) : labelOf(b);
    const d = va.localeCompare(vb, undefined, { sensitivity: 'base' });
    return d !== 0 ? dirMul * d : byLabel(a, b);
  };

  // Ignore a stale `mineOnly` once the filter is hidden (can't get stuck filtered),
  // and always keep the selected queue visible even when it isn't owned.
  const effectiveMineOnly = showFilter && mineOnly;
  const queueRows = virtualPersonalQueue ? [...queues, virtualPersonalQueue] : queues;
  const visible = queueRows
    .filter((queue) => !effectiveMineOnly || isQueueOwner(queue, reviewer) || queue.queue_id === selectedQueueId)
    .filter(
      (queue) =>
        !searchTerm ||
        [labelOf(queue), ...(showOwner ? [ownerOf(queue), ...(queue.users ?? [])] : [])].some((value) =>
          value.toLowerCase().includes(searchTerm),
        ),
    )
    .sort(compare);

  return (
    <div
      css={{
        display: 'flex',
        flexDirection: 'column',
        gap: 'var(--db-space-4)',
        height: '100%',
        minHeight: 0,
        paddingRight: 'var(--db-space-2)',
        overflow: 'auto',
      }}
    >
      {(canManage || canCreateQueue) && (
        <div css={{ display: 'flex', alignItems: 'center', gap: 'var(--db-space-1)', flexWrap: 'wrap' }}>
          {/* Managing questions needs MANAGE; creating a queue only needs EDIT. */}
          {canManage && (
            <Button componentId={`${CID}.manage-questions`} icon={<GearIcon />} onClick={onManageQuestions}>
              <FormattedMessage
                defaultMessage="Manage questions"
                description="Review queue sidebar: manage-questions button"
              />
            </Button>
          )}
          {canCreateQueue && (
            <Button componentId={`${CID}.new-queue`} icon={<PlusIcon />} onClick={onNewQueue}>
              <FormattedMessage defaultMessage="New queue" description="Review queue: create-queue button" />
            </Button>
          )}
        </div>
      )}

      {showFilter && queues.length > 0 && (
        <SegmentedControlGroup
          name="review-queue-owner-filter"
          componentId={`${CID}.owner-filter`}
          size="small"
          value={mineOnly ? 'mine' : 'all'}
          onChange={(e) => setMineOnly(e.target.value === 'mine')}
        >
          <SegmentedControlButton value="all">
            <FormattedMessage defaultMessage="All queues" description="Review queue sidebar: show-all-queues filter" />
          </SegmentedControlButton>
          <SegmentedControlButton value="mine">
            <FormattedMessage
              defaultMessage="My queues"
              description="Review queue sidebar: show-only-owned-queues filter"
            />
          </SegmentedControlButton>
        </SegmentedControlGroup>
      )}

      {queues.length > 0 && (
        <TableFilterInput
          componentId="mlflow.experiment-review-queue.sidebar.search"
          aria-label={searchLabel}
          placeholder={searchLabel}
          value={search}
          onChange={(event) => onSearchChange(event.target.value)}
          onClear={() => onSearchChange('')}
          ignoreFilterMediaSizing
        />
      )}

      {queues.length > 0 && (
        <div
          css={{
            display: 'flex',
            alignItems: 'center',
            gap: 'var(--db-space-2)',
            padding: '0 var(--db-space-2)',
            borderBottom: '1px solid var(--db-border-base)',
            paddingBottom: 'var(--db-space-1)',
          }}
        >
          <SortHeader
            label={<FormattedMessage defaultMessage="Queue" description="Review queue sidebar: queue-name column" />}
            active={sortKey === 'name'}
            dir={sortDir}
            align="left"
            onClick={() => toggleSort('name')}
          />
          {showOwner && (
            <SortHeader
              label={<FormattedMessage defaultMessage="Owner" description="Review queue sidebar: queue-owner column" />}
              active={sortKey === 'owner'}
              dir={sortDir}
              width={OWNER_COL_WIDTH}
              align="left"
              onClick={() => toggleSort('owner')}
            />
          )}
          <SortHeader
            label={
              <FormattedMessage
                defaultMessage="To do"
                description="Review queue sidebar: still-to-review count column"
              />
            }
            active={sortKey === 'todo'}
            dir={sortDir}
            width={COUNT_COL_WIDTH}
            align="right"
            onClick={() => toggleSort('todo')}
          />
        </div>
      )}

      {visible.length > 0 ? (
        <div css={{ display: 'flex', flexDirection: 'column', gap: 'var(--db-space-1)' }}>
          {visible.map((queue) => (
            <QueueRow
              key={queue.queue_id}
              label={labelOf(queue)}
              owner={ownerOf(queue)}
              showOwner={showOwner}
              pending={pendingByQueueId.get(queue.queue_id)}
              inspectable={inspectable(queue)}
              selected={queue.queue_id ? queue.queue_id === selectedQueueId : myReviewsSelected}
              onSelect={() => (queue.queue_id ? onSelect(queue.queue_id) : onSelectMyReviews?.())}
            />
          ))}
        </div>
      ) : searchTerm && queues.length > 0 ? (
        <div role="status" css={{ paddingLeft: 'var(--db-space-2)' }}>
          <Typography.Text color="secondary">
            <FormattedMessage
              defaultMessage="No queues match your search."
              description="Review queue sidebar: empty state for queue search"
            />
          </Typography.Text>
        </div>
      ) : (
        effectiveMineOnly &&
        queues.length > 0 && (
          <Typography.Text color="secondary" css={{ paddingLeft: 'var(--db-space-2)' }}>
            <FormattedMessage
              defaultMessage="You don't own any queues yet. Switch to All queues to find other queues."
              description="Review queue sidebar: empty state for the My-queues filter"
            />
          </Typography.Text>
        )
      )}
    </div>
  );
};
