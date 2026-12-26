import { useCallback, useLayoutEffect, useMemo, useRef, useState } from 'react';

import {
  Button,
  Checkbox,
  CheckCircleIcon,
  DropdownMenu,
  PencilIcon,
  GearIcon,
  LinkOffIcon,
  NewWindowIcon,
  PlusIcon,
  SegmentedControlButton,
  SegmentedControlGroup,
  ShareIcon,
  SimpleSelect,
  SimpleSelectOption,
  Table,
  TableCell,
  TableHeader,
  TableRow,
  Tag,
  Tooltip,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { useGetTracesById } from '@databricks/web-shared/model-trace-explorer';
import { FormattedMessage, useIntl, type IntlShape } from 'react-intl';

import { displayUser } from './hooks/useReviewer';
import { sameUser } from './queuePermissions';
import { ReviewQueueAutoAssignModal } from './ReviewQueueAutoAssignModal';
import { ReviewQueueEmptyState } from './ReviewQueueEmptyState';
import { ReviewQueueItemAssigneesModal } from './ReviewQueueItemAssigneesModal';
import type { ReviewQueueItem, ReviewStatus } from './types';

const CID = 'mlflow.experiment-review-queue.list';

const STATUS_META: Record<ReviewStatus, { color: 'turquoise' | 'lime' | 'charcoal' | 'lemon' }> = {
  PENDING: { color: 'lemon' },
  DECLINED: { color: 'charcoal' },
  COMPLETE: { color: 'lime' },
};

const PendingDot = () => {
  return (
    <span
      css={{
        display: 'inline-block',
        width: 'var(--db-size-2)',
        height: 'var(--db-size-2)',
        borderRadius: '50%',
        // The dot is the tag's icon; caution text keeps contrast against the lemon fill.
        backgroundColor: 'var(--db-caution-text)',
        flexShrink: 0,
      }}
    />
  );
};

export const StatusTag = ({ status }: { status: ReviewStatus }) => {
  const label: Record<ReviewStatus, React.ReactNode> = {
    PENDING: <FormattedMessage defaultMessage="Needs review" description="Review queue status: pending" />,
    COMPLETE: <FormattedMessage defaultMessage="Reviewed" description="Review queue status: complete" />,
    DECLINED: <FormattedMessage defaultMessage="Declined" description="Review queue status: declined" />,
  };
  const icon: Record<ReviewStatus, React.ReactNode> = {
    PENDING: <PendingDot />,
    COMPLETE: <CheckCircleIcon />,
    DECLINED: null,
  };
  return (
    <Tag
      componentId={`${CID}.status-tag`}
      color={STATUS_META[status].color}
      icon={icon[status]}
      css={{ paddingLeft: 'var(--db-space-1)', paddingRight: 'var(--db-space-1)' }}
    >
      {label[status]}
    </Tag>
  );
};

const formatAgo = (ms: number, nowMs: number, intl: IntlShape) => {
  // Floor each tier (not round): the label is "X ago", so it must never round up
  // past its own threshold (e.g. 59.5 min must read "59m ago", not skip to "1h ago").
  const seconds = Math.max(0, Math.floor((nowMs - ms) / 1000));
  if (seconds < 60) {
    return intl.formatMessage({
      defaultMessage: 'just now',
      description: 'Review queue table: date-added cell, less than a minute ago',
    });
  }
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) {
    return intl.formatMessage(
      { defaultMessage: '{minutes}m ago', description: 'Review queue table: date-added cell, minutes ago' },
      { minutes },
    );
  }
  const hours = Math.floor(minutes / 60);
  if (hours < 24) {
    return intl.formatMessage(
      { defaultMessage: '{hours}h ago', description: 'Review queue table: date-added cell, hours ago' },
      { hours },
    );
  }
  return intl.formatMessage(
    { defaultMessage: '{days}d ago', description: 'Review queue table: date-added cell, days ago' },
    { days: Math.floor(hours / 24) },
  );
};

type ColumnKey = 'request' | 'response' | 'status' | 'creation_time_ms';
type SortDirection = 'asc' | 'desc' | 'none';
type StatusFilter = 'all' | 'PENDING' | 'completed';

const STATUS_ORDER: Record<ReviewStatus, number> = { PENDING: 0, COMPLETE: 1, DECLINED: 2 };

const ASSIGNEES_COLUMN_STYLE = { flex: 1, minWidth: 120 };

const COLUMNS: { key: ColumnKey; label: React.ReactNode; flex: number; sortable?: boolean }[] = [
  {
    key: 'request',
    label: <FormattedMessage defaultMessage="Request" description="Review queue table: request column" />,
    flex: 2,
  },
  {
    key: 'response',
    label: <FormattedMessage defaultMessage="Response" description="Review queue table: response column" />,
    flex: 2,
  },
  {
    key: 'status',
    label: <FormattedMessage defaultMessage="Status" description="Review queue table: status column" />,
    flex: 1,
    sortable: true,
  },
  {
    key: 'creation_time_ms',
    label: <FormattedMessage defaultMessage="Date added" description="Review queue table: date-added column" />,
    flex: 1,
    sortable: true,
  },
];

export interface ReviewSourceFilterProps {
  value: string;
  options: { value: string; label: string }[];
  onChange: (value: string) => void;
}

export const ReviewSourceFilter = ({ value, options, onChange }: ReviewSourceFilterProps) => (
  <DropdownMenu.Root modal={false}>
    <DropdownMenu.Trigger asChild>
      <Button componentId={`${CID}.source-filter`}>
        {options.find((option) => option.value === value)?.label ?? options[0]?.label}
      </Button>
    </DropdownMenu.Trigger>
    <DropdownMenu.Content align="start">
      {options.map((option) => (
        <DropdownMenu.CheckboxItem
          key={option.value}
          componentId={`${CID}.source-filter.option`}
          checked={option.value === value}
          onCheckedChange={() => onChange(option.value)}
        >
          <DropdownMenu.ItemIndicator />
          {option.label}
        </DropdownMenu.CheckboxItem>
      ))}
    </DropdownMenu.Content>
  </DropdownMenu.Root>
);

export const ReviewQueueList = ({
  items,
  title,
  questionCount,
  onOpen,
  nowMs,
  latestQuestionCreatedAtMs,
  latestQuestionCreatedAtMsByQueueId,
  unavailableSourceNames,
  onRemoveItems,
  isRemovingItems,
  onCopyLink,
  onManageQueue,
  onDeleteQueue,
  onGoToTraces,
  queueReviewers,
  canAssignItems,
  isAvailableForReview,
  getItemKey = (item) => item.item_id,
  getSourceLabel,
  sourceFilter,
}: {
  items: ReviewQueueItem[];
  /** Queue name shown in the header, next to the question count + gear menu. */
  title?: React.ReactNode;
  /** Number of questions the queue asks, shown under the name. */
  questionCount?: number;
  onOpen: (item: ReviewQueueItem) => void;
  nowMs: number;
  /** Newest question's creation time; flags completed traces reviewed before it. */
  latestQuestionCreatedAtMs?: number;
  /** Per-source equivalent for a personal view spanning multiple queues. */
  latestQuestionCreatedAtMsByQueueId?: Map<string, number>;
  /** Sources omitted because their items could not be loaded. */
  unavailableSourceNames?: string[];
  /** When provided, rows become checkbox-selectable and a delete action appears
   *  so the queue's manager can remove traces from this view. The returned promise
   *  MUST reject if the removal fails: on rejection the list keeps the selection so
   *  the reviewer can retry, and the caller is responsible for surfacing the error.
   *  A caller that swallows the failure (resolves anyway) will clear the selection
   *  as if it succeeded. */
  onRemoveItems?: (itemIds: string[]) => Promise<void>;
  isRemovingItems?: boolean;
  /** Copy a shareable link to this queue; `startReview` deep-links into the
   *  focused review of the first to-do trace. Permission-free, so unlike the
   *  manage/delete actions it's offered to every viewer. */
  onCopyLink?: (opts: { startReview: boolean }) => void;
  /** When provided (editable custom queues only), a gear menu offers
   *  "Manage queue"; `onDeleteQueue`, when also provided, adds "Delete queue". */
  onManageQueue?: () => void;
  onDeleteQueue?: () => void;
  onGoToTraces?: () => void;
  /** Present for custom queues that support item assignments. */
  queueReviewers?: string[];
  canAssignItems?: boolean;
  isAvailableForReview?: (item: ReviewQueueItem) => boolean;
  /** Stable row key when the same trace appears in more than one source queue. */
  getItemKey?: (item: ReviewQueueItem) => string;
  getSourceLabel?: (item: ReviewQueueItem) => string | undefined;
  sourceFilter?: ReviewSourceFilterProps;
}) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const [selection, setSelected] = useState<Set<string>>(new Set());
  const itemIds = new Set(items.map((item) => item.item_id));
  const selectionAnchor = useRef<string>();
  const selectable = Boolean(onRemoveItems);
  const [editingAssignees, setEditingAssignees] = useState<ReviewQueueItem>();
  const [bulkAssign, setBulkAssign] = useState<{ queueId: string; itemIds: string[]; operation: 'add' | 'remove' }>();
  const [autoAssign, setAutoAssign] = useState<{ queueId: string; itemIds?: string[] }>();
  const queueId = items[0]?.queue_id;
  const canAutoAssign = canAssignItems && Boolean(queueReviewers?.length) && items.length > 0;

  const [sortKey, setSortKey] = useState<ColumnKey | null>(null);
  const [sortDir, setSortDir] = useState<SortDirection>('none');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');
  const [assigneeFilter, setAssigneeFilter] = useState('all');
  const changeAssigneeFilter = useCallback((value: string) => {
    setAssigneeFilter(value);
    selectionAnchor.current = undefined;
    setSelected(new Set());
  }, []);

  useLayoutEffect(() => {
    if (assigneeFilter.startsWith('user:') && !queueReviewers?.includes(assigneeFilter.slice('user:'.length))) {
      changeAssigneeFilter('all');
    }
  }, [assigneeFilter, changeAssigneeFilter, queueReviewers]);

  const toggleSort = useCallback(
    (key: ColumnKey) => {
      if (sortKey !== key) {
        setSortKey(key);
        setSortDir('asc');
      } else if (sortDir === 'asc') {
        setSortDir('desc');
      } else {
        setSortKey(null);
        setSortDir('none');
      }
    },
    [sortKey, sortDir],
  );

  const { data: traces } = useGetTracesById(items.map((i) => i.item_id));
  const previewsById = useMemo(() => {
    const map = new Map<string, { input?: string; response?: string }>();
    (traces ?? []).forEach((t) => {
      const id = t?.info?.trace_id;
      if (id) {
        map.set(id, {
          input: t?.info?.request_preview,
          response: t?.info?.response_preview,
        });
      }
    });
    return map;
  }, [traces]);

  const assigneeItems = useMemo(() => {
    if (assigneeFilter === 'unassigned') {
      return items.filter((item) => !item.assignees?.length);
    }
    if (assigneeFilter.startsWith('user:')) {
      const username = assigneeFilter.slice('user:'.length);
      return items.filter((item) => item.assignees?.some((assignee) => sameUser(assignee, username)));
    }
    return items;
  }, [items, assigneeFilter]);
  const pendingCount = assigneeItems.filter((item) => item.status === 'PENDING').length;

  const filteredItems = useMemo(() => {
    let result = assigneeItems;
    if (statusFilter === 'PENDING') {
      result = result.filter((i) => i.status === 'PENDING');
    } else if (statusFilter === 'completed') {
      result = result.filter((i) => i.status !== 'PENDING');
    }
    if (sortKey && sortDir !== 'none') {
      const dir = sortDir === 'asc' ? 1 : -1;
      result = [...result].sort((a, b) => {
        if (sortKey === 'status') {
          return (STATUS_ORDER[a.status] - STATUS_ORDER[b.status]) * dir;
        }
        if (sortKey === 'creation_time_ms') {
          return (a.creation_time_ms - b.creation_time_ms) * dir;
        }
        return 0;
      });
    }
    return result;
  }, [assigneeItems, statusFilter, sortKey, sortDir]);

  const firstToReview = items.find((item) => item.status === 'PENDING' && (isAvailableForReview?.(item) ?? true));

  const visibleItemIds = new Set(filteredItems.map((item) => item.item_id));
  const selected = new Set([...selection].filter((id) => visibleItemIds.has(id)));
  const overAssignmentLimit = selected.size > 100;
  if (selected.size !== selection.size) setSelected(selected);

  const allSelected = filteredItems.length > 0 && filteredItems.every((i) => selected.has(i.item_id));
  const toggleSelect = (itemId: string, checked: boolean, selectRange: boolean) => {
    const anchor = selectionAnchor.current;
    selectionAnchor.current = itemId;
    const startIndex = selectRange ? filteredItems.findIndex((item) => item.item_id === anchor) : -1;
    let itemIds = [itemId];
    if (startIndex >= 0) {
      const endIndex = filteredItems.findIndex((item) => item.item_id === itemId);
      itemIds = filteredItems
        .slice(Math.min(startIndex, endIndex), Math.max(startIndex, endIndex) + 1)
        .map((item) => item.item_id);
    }

    setSelected((prev) => {
      const next = new Set(prev);
      itemIds.forEach((id) => {
        if (checked) {
          next.add(id);
        } else {
          next.delete(id);
        }
      });
      return next;
    });
  };
  const toggleAll = (checked: boolean) => {
    selectionAnchor.current = undefined;
    setSelected(checked ? new Set(filteredItems.map((i) => i.item_id)) : new Set());
  };
  const handleDelete = async () => {
    if (!onRemoveItems || selected.size === 0) {
      return;
    }
    const removing = [...selected];
    try {
      await onRemoveItems(removing);
      if (selectionAnchor.current !== undefined && removing.includes(selectionAnchor.current)) {
        selectionAnchor.current = undefined;
      }
      // Drop only the ids we actually removed, once the removal lands. Rebuilding
      // from the live `selected` preserves any rows the reviewer checked while the
      // request was in flight; on failure the selection is left intact for retry
      // (the caller surfaces the error).
      setSelected((prev) => {
        const next = new Set(prev);
        removing.forEach((id) => next.delete(id));
        return next;
      });
    } catch {
      // Surfaced by the caller's onRemoveItems; leave the selection intact.
    }
  };
  // Changing the filter drops any row selection: a row checked under one filter
  // would otherwise stay in `selected` after being filtered out of view, leaving
  // the delete action targeting rows the user can no longer see.
  const handleStatusFilterChange = (value: StatusFilter) => {
    setStatusFilter(value);
    toggleAll(false);
  };

  const colFlex = useMemo(() => {
    const map = new Map<ColumnKey, number>();
    COLUMNS.forEach((c) => map.set(c.key, c.flex));
    return map;
  }, []);

  const renderRow = (item: ReviewQueueItem) => {
    const itemKey = getItemKey(item);
    const itemLatestQuestionCreatedAtMs =
      latestQuestionCreatedAtMsByQueueId?.get(item.queue_id) ?? latestQuestionCreatedAtMs;
    const hasNewQuestions =
      item.status === 'COMPLETE' &&
      item.completed_time_ms != null &&
      itemLatestQuestionCreatedAtMs != null &&
      itemLatestQuestionCreatedAtMs > item.completed_time_ms;
    const previews = previewsById.get(item.item_id);
    return (
      <TableRow
        key={itemKey}
        onClick={() => onOpen(item)}
        css={{ cursor: 'pointer', '&:hover': { backgroundColor: 'var(--db-accent-surface-subtle)' } }}
      >
        {selectable && (
          <TableCell
            css={{ flex: '0 0 36px' }}
            onMouseDown={(event) => {
              if (event.shiftKey) {
                // Suppressing text selection also suppresses native focus.
                event.preventDefault();
                if (event.target instanceof Element) {
                  event.target.closest('label')?.control?.focus();
                }
              }
            }}
            onClick={(event) => {
              event.stopPropagation();
              if (event.shiftKey && event.target instanceof Element) {
                const control = event.target.closest('label')?.control;
                // The checkbox label forwards a click without its modifier keys.
                if (control && control !== event.target) {
                  event.preventDefault();
                  toggleSelect(item.item_id, !selected.has(item.item_id), true);
                }
              }
            }}
          >
            <Checkbox
              componentId={`${CID}.select-row`}
              isChecked={selected.has(item.item_id)}
              onChange={(checked, event) => toggleSelect(item.item_id, checked, event.nativeEvent.shiftKey)}
            />
          </TableCell>
        )}
        <TableCell css={{ flex: colFlex.get('request') }}>
          <Typography.Text ellipsis color="secondary">
            {previews?.input || '—'}
          </Typography.Text>
        </TableCell>
        <TableCell css={{ flex: colFlex.get('response') }}>
          <Typography.Text ellipsis color="secondary">
            {previews?.response || '—'}
          </Typography.Text>
        </TableCell>
        <TableCell
          css={{ flex: colFlex.get('status'), display: 'flex', alignItems: 'center', gap: 'var(--db-space-1)' }}
        >
          <StatusTag status={item.status} />
          {hasNewQuestions && (
            <Tag componentId={`${CID}.new-questions-tag`} color="lemon">
              <FormattedMessage
                defaultMessage="New questions"
                description="Review queue: badge when a question was added after the trace was completed"
              />
            </Tag>
          )}
        </TableCell>
        <TableCell css={{ flex: colFlex.get('creation_time_ms') }}>
          {formatAgo(item.creation_time_ms, nowMs, intl)}
        </TableCell>
        {queueReviewers && (
          <TableCell css={ASSIGNEES_COLUMN_STYLE}>
            <div css={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 4 }}>
              <Typography.Text ellipsis color="secondary" css={{ minWidth: 0 }}>
                {item.assignees?.length ? (
                  item.assignees.join(', ')
                ) : (
                  <FormattedMessage
                    defaultMessage="Unassigned"
                    description="Review queue item with no specific assignees"
                  />
                )}
              </Typography.Text>
              {canAssignItems && queueReviewers.length > 0 && (
                <Button
                  componentId="mlflow.experiment-review-queue.list.edit-assignees"
                  size="small"
                  type="tertiary"
                  icon={<PencilIcon />}
                  css={{ flexShrink: 0 }}
                  aria-label={intl.formatMessage({
                    defaultMessage: 'Edit assignees',
                    description: 'Review queue row action that opens the assignee editor',
                  })}
                  onClick={(event) => {
                    event.stopPropagation();
                    setEditingAssignees(item);
                  }}
                />
              )}
            </div>
          </TableCell>
        )}
        {getSourceLabel && (
          <TableCell css={{ flex: 1 }}>
            <Typography.Text ellipsis>{getSourceLabel(item)}</Typography.Text>
          </TableCell>
        )}
      </TableRow>
    );
  };

  return (
    <div css={{ display: 'flex', flexDirection: 'column', height: '100%', minHeight: 0, gap: 'var(--db-space-2)' }}>
      {(title || selectable || onCopyLink || onManageQueue || onDeleteQueue) && (
        <div css={{ display: 'flex', flexWrap: 'wrap', alignItems: 'flex-start', gap: 'var(--db-space-2)' }}>
          <div css={{ minWidth: 0 }}>
            <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.xs / 2, minWidth: 0 }}>
              <Typography.Title level={3} withoutMargins ellipsis css={{ minWidth: 0 }}>
                {title}
              </Typography.Title>
              {(onManageQueue || onDeleteQueue) && (
                <DropdownMenu.Root modal={false}>
                  <DropdownMenu.Trigger asChild>
                    <Button
                      componentId={`${CID}.queue-settings-trigger`}
                      icon={<GearIcon />}
                      aria-label={intl.formatMessage({
                        defaultMessage: 'Queue settings',
                        description: 'Review queue header: queue settings gear button aria label',
                      })}
                    />
                  </DropdownMenu.Trigger>
                  <DropdownMenu.Content align="start">
                    {onManageQueue && (
                      <DropdownMenu.Item componentId={`${CID}.manage-queue`} onClick={onManageQueue}>
                        <FormattedMessage
                          defaultMessage="Manage queue"
                          description="Review queue header: manage-queue menu item"
                        />
                      </DropdownMenu.Item>
                    )}
                    {canAutoAssign && queueId && (
                      <DropdownMenu.Item
                        componentId="mlflow.experiment-review-queue.list.auto-assign"
                        onClick={() => setAutoAssign({ queueId })}
                      >
                        <FormattedMessage
                          defaultMessage="Auto-assign items"
                          description="Review queue settings action to automatically assign queue items"
                        />
                      </DropdownMenu.Item>
                    )}
                    {onDeleteQueue && (
                      <DropdownMenu.Item danger componentId={`${CID}.delete-queue`} onClick={onDeleteQueue}>
                        <FormattedMessage
                          defaultMessage="Delete queue"
                          description="Review queue header: delete-queue menu item"
                        />
                      </DropdownMenu.Item>
                    )}
                  </DropdownMenu.Content>
                </DropdownMenu.Root>
              )}
            </div>
            {questionCount != null && (
              <Typography.Text size="sm" color="secondary">
                <FormattedMessage
                  defaultMessage="{count, plural, one {# question} other {# questions}}"
                  description="Review queue header: number of questions the queue asks"
                  values={{ count: questionCount }}
                />
              </Typography.Text>
            )}
          </div>
          {queueReviewers && items.length > 0 && (
            <SimpleSelect
              componentId="mlflow.experiment-review-queue.list.assignee-filter"
              label={intl.formatMessage({
                defaultMessage: 'Filter by assignee',
                description: 'Review queue assignee filter',
              })}
              value={assigneeFilter}
              onChange={(event) => changeAssigneeFilter(event.target.value)}
            >
              <SimpleSelectOption value="all">
                <FormattedMessage
                  defaultMessage="All assignees"
                  description="Show review queue items regardless of assignment"
                />
              </SimpleSelectOption>
              <SimpleSelectOption value="unassigned">
                <FormattedMessage
                  defaultMessage="Unassigned"
                  description="Filter the review queue to items with no assignee"
                />
              </SimpleSelectOption>
              {queueReviewers.map((username) => (
                <SimpleSelectOption key={username} value={`user:${username}`}>
                  {username}
                </SimpleSelectOption>
              ))}
            </SimpleSelect>
          )}
          {sourceFilter && <ReviewSourceFilter {...sourceFilter} />}
          <div css={{ flex: 1 }} />
          {firstToReview && (
            <Button componentId={`${CID}.start-review`} type="primary" onClick={() => onOpen(firstToReview)}>
              <FormattedMessage defaultMessage="Start review" description="Review queue: start-review button" />
            </Button>
          )}
          {onCopyLink && (
            <DropdownMenu.Root modal={false}>
              <DropdownMenu.Trigger asChild>
                <Button
                  componentId={`${CID}.share-trigger`}
                  icon={<ShareIcon />}
                  aria-label={intl.formatMessage({
                    defaultMessage: 'Share queue',
                    description: 'Review queue header: share queue button aria label',
                  })}
                />
              </DropdownMenu.Trigger>
              <DropdownMenu.Content align="end">
                <DropdownMenu.Item componentId={`${CID}.copy-link`} onClick={() => onCopyLink({ startReview: false })}>
                  <FormattedMessage
                    defaultMessage="Share queue link"
                    description="Review queue share dropdown: copies a link to the queue's list view"
                  />
                </DropdownMenu.Item>
                <DropdownMenu.Item
                  componentId={`${CID}.copy-start-review-link`}
                  onClick={() => onCopyLink({ startReview: true })}
                >
                  <FormattedMessage
                    defaultMessage="Share review link"
                    description="Review queue share dropdown: copies a link that opens the first pending trace for review"
                  />
                </DropdownMenu.Item>
              </DropdownMenu.Content>
            </DropdownMenu.Root>
          )}
          {canAutoAssign && queueId && selected.size > 0 && (
            <DropdownMenu.Root>
              <Tooltip
                componentId="mlflow.experiment-review-queue.list.bulk-assign-limit"
                content={
                  overAssignmentLimit && (
                    <FormattedMessage
                      defaultMessage="Select up to 100 traces to edit assignees."
                      description="Review queue selection limit for editing assignees"
                    />
                  )
                }
              >
                {/* eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- Keyboard access to the disabled action tooltip. */}
                <span tabIndex={overAssignmentLimit ? 0 : undefined}>
                  <DropdownMenu.Trigger asChild>
                    <Button
                      componentId="mlflow.experiment-review-queue.list.bulk-assign"
                      disabled={overAssignmentLimit}
                    >
                      <FormattedMessage
                        defaultMessage="Edit selected assignees"
                        description="Open the selected-item reviewer actions"
                      />
                    </Button>
                  </DropdownMenu.Trigger>
                </span>
              </Tooltip>
              <DropdownMenu.Content align="end">
                <DropdownMenu.Item
                  componentId="mlflow.experiment-review-queue.list.bulk-add-assignees"
                  onClick={() => setBulkAssign({ queueId, itemIds: [...selected], operation: 'add' })}
                >
                  <FormattedMessage
                    defaultMessage="Add assignees"
                    description="Add reviewers to selected review queue items"
                  />
                </DropdownMenu.Item>
                <DropdownMenu.Item
                  componentId="mlflow.experiment-review-queue.list.bulk-remove-assignees"
                  onClick={() => setBulkAssign({ queueId, itemIds: [...selected], operation: 'remove' })}
                >
                  <FormattedMessage
                    defaultMessage="Remove assignees"
                    description="Remove reviewers from selected review queue items"
                  />
                </DropdownMenu.Item>
              </DropdownMenu.Content>
            </DropdownMenu.Root>
          )}
          {canAutoAssign && queueId && selected.size > 0 && (
            <Tooltip
              componentId="mlflow.experiment-review-queue.list.auto-assign-limit"
              content={
                overAssignmentLimit && (
                  <FormattedMessage
                    defaultMessage="Select up to 100 traces, or choose Auto-assign items in queue settings to assign across the whole queue."
                    description="Review queue selection limit and alternative queue-wide action"
                  />
                )
              }
            >
              {/* eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- Keyboard access to the disabled action tooltip. */}
              <span tabIndex={overAssignmentLimit ? 0 : undefined}>
                <Button
                  componentId="mlflow.experiment-review-queue.list.auto-assign-selected"
                  disabled={overAssignmentLimit}
                  onClick={() => setAutoAssign({ queueId, itemIds: [...selected] })}
                >
                  <FormattedMessage
                    defaultMessage="Auto-assign selected"
                    description="Review queue action to auto-assign only selected items"
                  />
                </Button>
              </span>
            </Tooltip>
          )}
          {selectable && selected.size > 0 && (
            <Tooltip
              componentId={`${CID}.unassign-selected.tooltip`}
              content={intl.formatMessage(
                {
                  defaultMessage: 'Unassign {count, plural, one {# trace} other {# traces}} from the queue',
                  description:
                    'Review queue: tooltip explaining that the button removes the selected traces from the queue (the traces themselves are not deleted)',
                },
                { count: selected.size },
              )}
            >
              <Button
                componentId={`${CID}.delete-selected`}
                icon={<LinkOffIcon />}
                disabled={isRemovingItems}
                loading={isRemovingItems}
                onClick={handleDelete}
              >
                <FormattedMessage
                  defaultMessage="Unassign"
                  description="Review queue: button that removes the selected traces from the queue (the traces themselves are not deleted)"
                />
              </Button>
            </Tooltip>
          )}
        </div>
      )}

      {unavailableSourceNames && unavailableSourceNames.length > 0 && (
        <Typography.Text color="error" aria-live="polite">
          <FormattedMessage
            defaultMessage="Could not load reviews from: {sources}"
            description="Personal review list: source queues whose items could not be loaded"
            values={{ sources: unavailableSourceNames.join(', ') }}
          />
        </Typography.Text>
      )}

      {items.length === 0 ? (
        <ReviewQueueEmptyState
          title={
            <FormattedMessage
              defaultMessage="No traces in this queue yet"
              description="Review queue: empty queue title"
            />
          }
          description={
            <FormattedMessage
              defaultMessage="Add traces from the Traces tab to start reviewing them with your team."
              description="Review queue: empty queue description"
            />
          }
          button={
            onGoToTraces && (
              <Button
                componentId={`${CID}.go-to-traces`}
                type="primary"
                icon={<PlusIcon />}
                endIcon={<NewWindowIcon />}
                onClick={onGoToTraces}
              >
                <FormattedMessage
                  defaultMessage="Add traces"
                  description="Review queue: button to navigate to Traces tab"
                />
              </Button>
            )
          }
        />
      ) : (
        <>
          <SegmentedControlGroup
            name={`${CID}.status-filter`}
            componentId={`${CID}.status-filter`}
            value={statusFilter}
            onChange={(event) => handleStatusFilterChange(event.target.value as StatusFilter)}
          >
            <SegmentedControlButton value="all">
              <FormattedMessage
                defaultMessage="All ({count})"
                description="Review queue status filter: all"
                values={{ count: assigneeItems.length }}
              />
            </SegmentedControlButton>
            <SegmentedControlButton value="PENDING">
              <FormattedMessage
                defaultMessage="Needs review ({count})"
                description="Review queue status filter: needs review"
                values={{ count: pendingCount }}
              />
            </SegmentedControlButton>
            <SegmentedControlButton value="completed">
              <FormattedMessage
                defaultMessage="Completed ({count})"
                description="Review queue status filter: completed"
                values={{ count: assigneeItems.length - pendingCount }}
              />
            </SegmentedControlButton>
          </SegmentedControlGroup>
          <div css={{ flex: 1, minHeight: 0, overflow: 'auto' }}>
            <Table>
              <TableRow isHeader>
                {selectable && (
                  <TableHeader componentId={`${CID}.select-header`} css={{ flex: '0 0 36px' }}>
                    <Checkbox
                      componentId={`${CID}.select-all`}
                      isChecked={allSelected}
                      onChange={(checked) => toggleAll(checked)}
                    />
                  </TableHeader>
                )}
                {COLUMNS.map((col) => (
                  <TableHeader
                    key={col.key}
                    componentId={`${CID}.header`}
                    css={{ flex: col.flex }}
                    sortable={col.sortable}
                    sortDirection={sortKey === col.key ? sortDir : 'none'}
                    onToggleSort={col.sortable ? () => toggleSort(col.key) : undefined}
                  >
                    {col.label}
                  </TableHeader>
                ))}
                {queueReviewers && (
                  <TableHeader
                    componentId="mlflow.experiment-review-queue.list.assignees-header"
                    css={ASSIGNEES_COLUMN_STYLE}
                  >
                    <FormattedMessage defaultMessage="Assignees" description="Review queue item assignees column" />
                  </TableHeader>
                )}
                {getSourceLabel && (
                  <TableHeader componentId={`${CID}.source-header`} css={{ flex: 1 }}>
                    <FormattedMessage defaultMessage="Source" description="Personal review queue source column" />
                  </TableHeader>
                )}
              </TableRow>

              {filteredItems.length === 0 ? (
                <TableRow>
                  <TableCell css={{ flex: 1 }}>
                    <Typography.Text color="secondary">
                      <FormattedMessage
                        defaultMessage="No traces match this filter."
                        description="Review queue table: empty state when the active status filter matches no traces"
                      />
                    </Typography.Text>
                  </TableCell>
                </TableRow>
              ) : (
                filteredItems.map(renderRow)
              )}
            </Table>
          </div>
        </>
      )}
      {autoAssign && queueReviewers && (
        <ReviewQueueAutoAssignModal
          queueId={autoAssign.queueId}
          reviewers={queueReviewers}
          itemIds={autoAssign.itemIds?.filter((id) => itemIds.has(id))}
          onClose={() => setAutoAssign(undefined)}
        />
      )}
      {editingAssignees && queueReviewers && (
        <ReviewQueueItemAssigneesModal
          target={{ item: editingAssignees }}
          reviewers={queueReviewers}
          onClose={() => setEditingAssignees(undefined)}
        />
      )}
      {bulkAssign && queueReviewers && (
        <ReviewQueueItemAssigneesModal
          target={{ ...bulkAssign, itemIds: bulkAssign.itemIds.filter((id) => itemIds.has(id)) }}
          reviewers={queueReviewers}
          onClose={() => setBulkAssign(undefined)}
        />
      )}
    </div>
  );
};
