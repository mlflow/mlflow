import React, { lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { Button, Modal, PlusIcon, TableSkeleton } from '@databricks/design-system';
import {
  ModelTraceExplorerResizablePane,
  useGetTracesById,
  type ModelTraceExplorerDisplayMode,
} from '@databricks/web-shared/model-trace-explorer';
import { FormattedMessage, useIntl } from 'react-intl';

import { useListLabelSchemasQuery } from '../../components/label-schemas';
import { useLocation, useParams } from '../../../common/utils/RoutingUtils';
import Utils from '../../../common/utils/Utils';
import { copyToClipboard } from '../../../common/utils/copyToClipboard';
import Routes from '../../routes';
import { useMlflowSidebar } from '../../../common/contexts/MlflowSidebarContext';
import { useIsAuthAvailable } from '../../../account/hooks';
import { CreateReviewQueueModal } from './CreateReviewQueueModal';
import { FocusedReview } from './FocusedReview';
import { ManageQuestionsModal } from './ManageQuestionsModal';
import { QueueSettingsModal } from './QueueSettingsModal';
import { ReviewQueueEmptyState } from './ReviewQueueEmptyState';
import { ReviewQueueList, ReviewSourceFilter, type ReviewSourceFilterProps } from './ReviewQueueList';
import { ReviewQueueSidebar } from './ReviewQueueSidebar';
import { useCanEditReviews, useCanManageReviews } from './hooks/useCanManageReviews';
import { useDeleteReviewQueueMutation } from './hooks/useDeleteReviewQueueMutation';
import { useGetOrCreateUserQueueMutation } from './hooks/useGetOrCreateUserQueueMutation';
import { useListReviewQueueItemsQuery } from './hooks/useListReviewQueueItemsQuery';
import { useListReviewQueuesQuery } from './hooks/useListReviewQueuesQuery';
import { getPersonalReviewItemKey, usePersonalReviewItems } from './hooks/usePersonalReviewItems';
import {
  ALL_REVIEW_SOURCES,
  getReviewQueuePageRoute,
  useReviewQueueSearchParams,
} from './hooks/useReviewQueueSearchParams';
import { useUpdateReviewQueueMutation } from './hooks/useUpdateReviewQueueMutation';
import { useRemoveItemsFromReviewQueueMutation } from './hooks/useRemoveItemsFromReviewQueueMutation';
import { DEFAULT_REVIEWER, displayUser, useIsReviewerResolved, useReviewer } from './hooks/useReviewer';
import { useSetReviewQueueItemStatusMutation } from './hooks/useSetReviewQueueItemStatusMutation';
import {
  canDeleteQueue,
  canManageQueue,
  canRemoveQueueItems,
  isQueueMember,
  isReviewItemAvailable,
  sameUser,
} from './queuePermissions';
import { getReviewQueueCreateCustomViewUrl } from './reviewQueueCustomViewNavigation';
import { useHeaderVisibility } from '../experiment-page-tabs/ExperimentPageHeaderVisibilityContext';
import type { ReviewQueueItem, ReviewStatus } from './types';
import { useSetExperimentBreadcrumbTitle } from '../experiment-page-tabs/ExperimentPageRevampContext';

const isInPersonalReviewSource = (item: ReviewQueueItem, source: string) =>
  source === ALL_REVIEW_SOURCES || item.queue_id === source;

// Custom views pull in @a2ui (ESM-only); keep them off the review page's static module graph.
const LazyExperimentCustomViewDefinitionProvider = lazy(() =>
  import('../../components/experiment-page/components/traces-v3/ExperimentCustomViewDefinitionProvider').then(
    (module) => ({ default: module.ExperimentCustomViewDefinitionProvider }),
  ),
);

/**
 * Review tab — a master/detail surface modeled on the labeling-session page:
 * the reviewer's queues on the left, the selected queue's traces on the right.
 * Clicking a trace opens the full-page focused question-answering view (the
 * queue list collapses), with a "Back" control to return to the list.
 *
 * The left list of visible queues lives in `ReviewQueueSidebar`.
 */
const ExperimentReviewQueuePage = () => {
  const intl = useIntl();
  const { experimentId } = useParams<{ experimentId: string }>();
  const reviewer = useReviewer();
  // Completion stamps `completed_by` with the reviewer, so block it until the
  // identity is settled (an in-flight /users/current load reads as `default`).
  const reviewerResolved = useIsReviewerResolved();
  const authAvailable = useIsAuthAvailable();
  // MANAGE gates question management and owner reassignment; EDIT (+ownership)
  // gates queue create/manage and reviewing. Per-queue rules: queuePermissions.ts.
  const canManage = useCanManageReviews(experimentId ?? '');
  const canEdit = useCanEditReviews(experimentId ?? '');

  // Lives above the per-item FocusedReview remount so the chosen mode persists across items.
  const [traceViewDisplayMode, setTraceViewDisplayMode] = useState<ModelTraceExplorerDisplayMode>('default');
  const currentSearch = useLocation().search;

  // Queue selection and the trace open in focused review (null = show the
  // queue's trace table) live in the URL, so both are shareable links.
  const {
    selectedQueueId,
    myReviewsRequested,
    openItemId,
    startReviewRequested,
    reviewSource,
    queueSearch,
    setQueueSearch,
    selectQueue,
    selectMyReviews,
    setReviewSource,
    setOpenItemId,
    consumeStartReview,
  } = useReviewQueueSearchParams();
  const [manageOpen, setManageOpen] = useState(false);
  const [createOpen, setCreateOpen] = useState(false);
  // The queue open in "Manage queue" (questions + members), from the right-pane gear.
  const [editingQueueId, setEditingQueueId] = useState<string>();
  // The queue pending delete confirmation, from the right-pane gear.
  const [confirmDeleteQueueId, setConfirmDeleteQueueId] = useState<string>();
  const [paneWidth, setPaneWidth] = useState(320);

  const { reviewQueues, isLoading: queuesLoading } = useListReviewQueuesQuery({
    experimentId: experimentId ?? '',
    // Unscoped by reviewer on purpose: the server's `filter_list_review_queues`
    // narrows the list for non-managers.
  });
  const { labelSchemas } = useListLabelSchemasQuery({ experimentId: experimentId ?? '' });
  const { setReviewQueueItemStatusAsync, isSettingStatus } = useSetReviewQueueItemStatusMutation();
  const { removeItemsFromReviewQueueAsync, isRemovingItems } = useRemoveItemsFromReviewQueueMutation();
  const { deleteReviewQueueAsync, isDeletingQueue } = useDeleteReviewQueueMutation();
  const { updateReviewQueueAsync, isUpdatingQueue } = useUpdateReviewQueueMutation();
  const { getOrCreateUserQueueAsync } = useGetOrCreateUserQueueMutation();

  // No-auth catch-all: the reviewer's reserved `default` user queue. Ensure it
  // once on load (idempotent) so it appears in the sidebar before any item is
  // flagged. Best-effort — the mutation invalidates the queue list on success,
  // so the sidebar refreshes on its own; a failure just means the default queue
  // appears once the first item is flagged into it (the modal re-resolves it
  // and surfaces any error there). Authenticated MLflow has no default queue.
  useEffect(() => {
    if (!authAvailable && experimentId) {
      getOrCreateUserQueueAsync({ experiment_id: experimentId, user: DEFAULT_REVIEWER, created_by: reviewer }).catch(
        () => {},
      );
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [authAvailable, experimentId]);

  // Pre-select the reviewer's own USER queue once on load, so the right pane
  // opens on their queue instead of the "Select a queue" prompt. Fire-once (a
  // ref) rather than reacting to `selectedQueueId === undefined`: explicit
  // deselection (collapsing the sidebar's no-work group, or deleting the open
  // queue) must stick, not snap back to the USER queue. Gate on
  // `reviewerResolved` so a selection isn't committed against the `default`
  // fallback while `/users/current` is still in flight. A deep link
  // (`?selectedQueueId=...`) wins over auto-select via the undefined check;
  // `preserveStartReview` keeps a bare `?startReview=true` link's intent alive
  // through the auto-selection so it resolves against the visitor's own queue.
  const didAutoSelectQueue = useRef(false);
  useEffect(() => {
    if (didAutoSelectQueue.current || selectedQueueId !== undefined || queuesLoading || !reviewerResolved) {
      return;
    }
    const userQueue = reviewQueues.find((q) => q.queue_type === 'USER' && sameUser(q.name, reviewer));
    if (userQueue) {
      didAutoSelectQueue.current = true;
      selectQueue(userQueue.queue_id, { preserveStartReview: true });
    }
  }, [selectedQueueId, queuesLoading, reviewerResolved, reviewQueues, reviewer, selectQueue]);
  const selectedQueue = useMemo(
    () => reviewQueues.find((q) => q.queue_id === selectedQueueId) ?? null,
    [reviewQueues, selectedQueueId],
  );
  const ownUserQueue = reviewQueues.find((queue) => queue.queue_type === 'USER' && sameUser(queue.name, reviewer));
  const personalQueues = useMemo(
    () =>
      ownUserQueue
        ? []
        : reviewQueues.filter((queue) => queue.queue_type === 'CUSTOM' && isQueueMember(queue, reviewer)),
    [ownUserQueue, reviewQueues, reviewer],
  );
  const myReviewsSelected = myReviewsRequested && !ownUserQueue && personalQueues.length > 0;
  const personalReview = usePersonalReviewItems({
    queues: personalQueues,
    reviewer,
    authAvailable,
    enabled: myReviewsSelected,
  });
  useEffect(() => {
    if (myReviewsRequested && ownUserQueue) {
      selectQueue(ownUserQueue.queue_id, { preserveStartReview: true });
    }
  }, [myReviewsRequested, ownUserQueue, selectQueue]);
  useSetExperimentBreadcrumbTitle(
    myReviewsSelected
      ? displayUser(reviewer, intl)
      : selectedQueue
        ? selectedQueue.queue_type === 'USER'
          ? displayUser(selectedQueue.name, intl)
          : selectedQueue.name
        : undefined,
  );
  const editingQueue = useMemo(
    () => (editingQueueId ? (reviewQueues.find((q) => q.queue_id === editingQueueId) ?? null) : null),
    [reviewQueues, editingQueueId],
  );
  const confirmDeleteQueue = useMemo(
    () => (confirmDeleteQueueId ? (reviewQueues.find((q) => q.queue_id === confirmDeleteQueueId) ?? null) : null),
    [reviewQueues, confirmDeleteQueueId],
  );
  // Per-queue gates (see queuePermissions.ts). Delete is its own gate because a
  // manager may delete a USER queue, which has no manageable settings.
  const canManageSelectedQueue = selectedQueue ? canManageQueue(selectedQueue, reviewer, canManage, canEdit) : false;
  const canDeleteSelectedQueue = selectedQueue ? canDeleteQueue(selectedQueue, reviewer, canManage, canEdit) : false;
  const canRemoveItemsFromSelectedQueue = selectedQueue
    ? canRemoveQueueItems(selectedQueue, reviewer, canManage, canEdit)
    : false;
  // Reviewing needs EDIT + membership (server enforces both); a manager/owner who
  // isn't assigned gets a view-only pane with a self-assign affordance.
  const isAssignedToSelectedQueue = !!selectedQueue && (selectedQueue.users ?? []).some((u) => sameUser(u, reviewer));
  const canReviewSelectedQueue = !authAvailable || (canEdit && isAssignedToSelectedQueue);
  const isAvailableForReview = useCallback(
    (item: ReviewQueueItem) => isReviewItemAvailable(item, reviewer, authAvailable),
    [authAvailable, reviewer],
  );
  const handleAssignSelf =
    authAvailable && canManageSelectedQueue && !canReviewSelectedQueue && selectedQueue
      ? async () => {
          // KNOWN LIMITATION (V1): read-modify-write of the assignee list from a
          // possibly-stale snapshot races a concurrent manager edit. A server-side
          // append RPC would remove it.
          try {
            await updateReviewQueueAsync({
              queue_id: selectedQueue.queue_id,
              users: [...(selectedQueue.users ?? []), reviewer],
            });
          } catch (e) {
            Utils.displayGlobalErrorNotification(
              intl.formatMessage(
                {
                  defaultMessage: 'Could not assign yourself to the queue: {error}',
                  description: 'Review queue: error toast when self-assigning to a queue fails',
                },
                { error: e instanceof Error ? e.message : String(e) },
              ),
            );
          }
        }
      : undefined;

  const handleDeleteQueue = async (queueId: string) => {
    await deleteReviewQueueAsync({ queue_id: queueId });
    // Drop the selection if the queue that was open got deleted.
    if (selectedQueueId === queueId) {
      selectQueue(undefined);
    }
  };

  const {
    items: traces,
    isLoading: itemsLoading,
    refetch: refetchQueueItems,
  } = useListReviewQueueItemsQuery({
    queueId: selectedQueueId ?? '',
    enabled: Boolean(selectedQueueId),
  });
  const effectiveReviewSource = personalReview.sourceQueues.some((queue) => queue.queue_id === reviewSource)
    ? reviewSource
    : ALL_REVIEW_SOURCES;
  const personalRows = useMemo(
    () =>
      effectiveReviewSource === ALL_REVIEW_SOURCES
        ? personalReview.rows
        : personalReview.rows.filter((row) => isInPersonalReviewSource(row.item, effectiveReviewSource)),
    [effectiveReviewSource, personalReview.rows],
  );
  const personalOpenRow = useMemo(
    () => personalRows.find((row) => row.key === openItemId || row.item.item_id === openItemId),
    [openItemId, personalRows],
  );
  const activeTraces = myReviewsSelected ? personalRows.map((row) => row.item) : traces;
  const orderingTraces = myReviewsSelected ? personalReview.rows.map((row) => row.item) : activeTraces;
  const activeItemsLoading = myReviewsSelected ? personalReview.isLoading : itemsLoading;
  // Each trace's own creation time, to order the queue by when traces were
  // produced (not when they were added to the queue). Shares the cache with the
  // trace-list preview fetch.
  const { data: orderingTraceData } = useGetTracesById(orderingTraces.map((t) => t.item_id));
  const traceCreatedMsById = useMemo(() => {
    const map = new Map<string, number>();
    (orderingTraceData ?? []).forEach((t) => {
      const id = t?.info?.trace_id;
      const ms = t?.info?.request_time ? Date.parse(t.info.request_time) : NaN;
      if (id && !Number.isNaN(ms)) {
        map.set(id, ms);
      }
    });
    return map;
  }, [orderingTraceData]);
  const byTraceNewest = useCallback(
    (a: ReviewQueueItem, b: ReviewQueueItem) =>
      (traceCreatedMsById.get(b.item_id) ?? 0) - (traceCreatedMsById.get(a.item_id) ?? 0),
    [traceCreatedMsById],
  );
  // Queue order for review: completed (terminal) traces first, then the to-do
  // (pending) traces, each by trace creation time (newest first). This puts the
  // to-do traces contiguous at the end so "Start review" lands on the first
  // to-do and Next walks the rest through to the end. The same order drives both
  // the list display and the focused view's prev/next.
  const orderedTraces = useMemo(() => {
    const done = activeTraces.filter((t) => t.status !== 'PENDING').sort(byTraceNewest);
    const todo = activeTraces.filter((t) => t.status === 'PENDING').sort(byTraceNewest);
    return [...done, ...todo];
  }, [activeTraces, byTraceNewest]);

  // A `?startReview=true` deep link mirrors the "Start review" button: once
  // the selected queue's items are in, jump to the first to-do trace (or stay
  // on the list when there's none) and drop the one-shot intent param.
  useEffect(() => {
    if (!startReviewRequested || (!selectedQueue && !myReviewsSelected) || activeItemsLoading || !reviewerResolved) {
      return;
    }
    const firstToDo = orderedTraces.find((t) => t.status === 'PENDING' && isAvailableForReview(t));
    consumeStartReview(
      firstToDo ? (myReviewsSelected ? getPersonalReviewItemKey(firstToDo) : firstToDo.item_id) : null,
    );
  }, [
    startReviewRequested,
    selectedQueue,
    myReviewsSelected,
    activeItemsLoading,
    reviewerResolved,
    orderedTraces,
    consumeStartReview,
    isAvailableForReview,
  ]);

  // A user queue inherits all of the experiment's schemas; a custom queue uses
  // its explicit subset.
  const questionSchemas = useMemo(() => {
    if (myReviewsSelected) {
      const openQueue = personalOpenRow?.queue;
      const sourceQueues = openQueue
        ? [openQueue]
        : effectiveReviewSource === ALL_REVIEW_SOURCES
          ? personalReview.sourceQueues
          : personalReview.sourceQueues.filter((queue) => queue.queue_id === effectiveReviewSource);
      const schemaIds = new Set(sourceQueues.flatMap((queue) => queue.schema_ids ?? []));
      return labelSchemas.filter((schema) => schemaIds.has(schema.schema_id));
    }
    if (!selectedQueue) {
      return [];
    }
    if (selectedQueue.queue_type === 'USER') {
      return labelSchemas;
    }
    const ids = new Set(selectedQueue.schema_ids ?? []);
    return labelSchemas.filter((s) => ids.has(s.schema_id));
  }, [
    effectiveReviewSource,
    labelSchemas,
    myReviewsSelected,
    personalOpenRow,
    personalReview.sourceQueues,
    selectedQueue,
  ]);
  const latestQuestionCreatedAtMs = questionSchemas.reduce((max, s) => Math.max(max, s.created_at ?? 0), 0);
  const latestQuestionCreatedAtMsByQueueId = useMemo(
    () =>
      new Map(
        personalReview.sourceQueues.map((queue) => {
          const schemaIds = new Set(queue.schema_ids ?? []);
          return [
            queue.queue_id,
            labelSchemas.reduce(
              (max, schema) => (schemaIds.has(schema.schema_id) ? Math.max(max, schema.created_at ?? 0) : max),
              0,
            ),
          ] as const;
        }),
      ),
    [labelSchemas, personalReview.sourceQueues],
  );

  const openItem = useMemo(
    () =>
      myReviewsSelected ? (personalOpenRow?.item ?? null) : (traces.find((t) => t.item_id === openItemId) ?? null),
    [myReviewsSelected, openItemId, personalOpenRow, traces],
  );
  const nowMs = Date.now();

  // Focus mode (a trace open) dedicates the full page to the review: the queue
  // list (left pane) collapses below, and the app-shell sidebar collapses too.
  // We save the sidebar's state on entering and restore it on exit/unmount, so a
  // sidebar the user had already collapsed stays collapsed when they go back.
  const inFocusMode = Boolean(openItemId && openItem);
  // The chosen saved view lives in the focused-review provider, which unmounts on exit; start the
  // next focused review on Default view rather than custom mode with no view selected.
  useEffect(() => {
    if (!inFocusMode) {
      setTraceViewDisplayMode('default');
    }
  }, [inFocusMode]);
  const sidebar = useMlflowSidebar();
  // Read the sidebar context through a ref so the effect can collapse/restore it
  // without listing `sidebar` as a dependency — `setShowSidebar` changes the
  // context value on every toggle, and depending on it would re-run the effect
  // mid-focus-mode and fight its own write. The effect keys only on `inFocusMode`;
  // the cleanup restores the saved state on exit and on unmount.
  const sidebarRef = useRef(sidebar);
  sidebarRef.current = sidebar;
  const savedSidebarRef = useRef<boolean | null>(null);
  useEffect(() => {
    const current = sidebarRef.current;
    if (!current) {
      return undefined;
    }
    if (inFocusMode && savedSidebarRef.current === null) {
      savedSidebarRef.current = current.showSidebar;
      current.setShowSidebar(false);
    }
    return () => {
      const latest = sidebarRef.current;
      if (latest && savedSidebarRef.current !== null) {
        latest.setShowSidebar(savedSidebarRef.current);
        savedSidebarRef.current = null;
      }
    };
  }, [inFocusMode]);

  const { setHeaderHidden, setHeaderActionsHidden } = useHeaderVisibility();
  useEffect(() => {
    setHeaderHidden(inFocusMode);
    return () => setHeaderHidden(false);
  }, [inFocusMode, setHeaderHidden]);
  useEffect(() => {
    setHeaderActionsHidden(true);
    return () => setHeaderActionsHidden(false);
  }, [setHeaderActionsHidden]);

  // Copy a shareable link to the selected queue — plain, or with the
  // start-review intent so the recipient lands in the focused review of the
  // queue's first to-do trace.
  const copyQueueLink = async ({ startReview }: { startReview: boolean }) => {
    if (!experimentId || !selectedQueue) {
      return;
    }
    const path = getReviewQueuePageRoute(experimentId, selectedQueue.queue_id, { startReview });
    // `copyToClipboard` falls back to execCommand on insecure-HTTP contexts and
    // reports whether the copy actually landed — only confirm success when it did.
    const copied = await copyToClipboard(`${window.location.origin}${window.location.pathname}#${path}`);
    if (copied) {
      Utils.displayGlobalInfoNotification(
        intl.formatMessage({
          defaultMessage: 'Link copied to clipboard.',
          description: 'Review queue: toast after copying a shareable queue link',
        }),
        3,
      );
    } else {
      Utils.displayGlobalErrorNotification(
        intl.formatMessage({
          defaultMessage: 'Could not copy link to clipboard.',
          description: 'Review queue: toast when copying a shareable queue link fails',
        }),
        3,
      );
    }
  };

  const setOpenStatus = async (status: ReviewStatus) => {
    const queueId = myReviewsSelected ? openItem?.queue_id : selectedQueueId;
    if (!queueId || !openItem) {
      return;
    }
    await setReviewQueueItemStatusAsync({
      queue_id: queueId,
      item_id: openItem.item_id,
      status,
      // Attribution only applies to the terminal states; reopen clears it.
      completed_by: status === 'PENDING' ? undefined : reviewer,
    });
  };

  const changePersonalSource = (source: string) => {
    if (!personalOpenRow) {
      setReviewSource(source, { openItemId: null });
      return;
    }
    if (isInPersonalReviewSource(personalOpenRow.item, source)) {
      setReviewSource(source);
      return;
    }
    const rows = personalReview.rows
      .filter((row) => isInPersonalReviewSource(row.item, source))
      .sort((a, b) => byTraceNewest(a.item, b.item));
    const first = rows.find((row) => row.item.status === 'PENDING') ?? rows[0];
    setReviewSource(source, { openItemId: first?.key ?? null });
  };
  const personalSourceFilter: ReviewSourceFilterProps = {
    value: effectiveReviewSource,
    options: [
      {
        value: ALL_REVIEW_SOURCES,
        label: intl.formatMessage({
          defaultMessage: 'All queues',
          description: 'Personal review source filter: option for showing reviews from every queue',
        }),
      },
      ...personalReview.sourceQueues.map((queue) => ({ value: queue.queue_id, label: queue.name })),
    ],
    onChange: changePersonalSource,
  };
  const resolveNextPendingItem = async (candidates: ReviewQueueItem[]) => {
    if (candidates.length === 0) {
      return {};
    }
    const getKey = myReviewsSelected ? getPersonalReviewItemKey : (item: ReviewQueueItem) => item.item_id;
    const latestItems = myReviewsSelected
      ? (await personalReview.refetchRows()).map((row) => row.item)
      : ((await refetchQueueItems({ cancelRefetch: false, throwOnError: true })).data?.items ?? []);
    const latestByKey = new Map(latestItems.map((item) => [getKey(item), item]));
    const next = candidates.find((candidate) => {
      const latest = latestByKey.get(getKey(candidate));
      return latest?.status === 'PENDING' && isAvailableForReview(latest);
    });
    return { nextItemKey: next ? getKey(next) : undefined };
  };

  let rightContent: React.ReactNode;
  if (queuesLoading) {
    rightContent = <TableSkeleton lines={6} />;
  } else if (reviewQueues.length === 0) {
    rightContent = (
      <ReviewQueueEmptyState
        title={
          <FormattedMessage
            defaultMessage="Set up human review for your traces"
            description="Review queue: empty state title when no queues exist"
          />
        }
        description={
          <FormattedMessage
            defaultMessage="Review queues let your team evaluate trace quality with structured questions. Add traces to a queue from the Traces tab, or create a new queue to get started."
            description="Review queue: empty state description when no queues exist"
          />
        }
        button={
          // Same gates as the sidebar's buttons: EDIT creates a queue, MANAGE edits questions.
          (canEdit || canManage) && (
            <div css={{ display: 'flex', gap: 'var(--db-space-2)', justifyContent: 'center' }}>
              {canEdit && (
                <Button
                  componentId="mlflow.experiment-review-queue.empty-state-new-queue"
                  type="primary"
                  icon={<PlusIcon />}
                  onClick={() => setCreateOpen(true)}
                >
                  <FormattedMessage
                    defaultMessage="New queue"
                    description="Review queue: empty state button to create a new queue"
                  />
                </Button>
              )}
              {canManage && (
                <Button
                  componentId="mlflow.experiment-review-queue.empty-state-manage-questions"
                  onClick={() => setManageOpen(true)}
                >
                  <FormattedMessage
                    defaultMessage="Manage questions"
                    description="Review queue: empty state button to manage review questions"
                  />
                </Button>
              )}
            </div>
          )
        }
      />
    );
  } else if (!selectedQueue && !myReviewsSelected) {
    rightContent = (
      <ReviewQueueEmptyState
        title={
          <FormattedMessage
            defaultMessage="Select a queue to get started"
            description="Review queue: empty state title when no queue selected"
          />
        }
        description={
          <FormattedMessage
            defaultMessage="Review queues let you organize traces for human evaluation. Select a queue from the sidebar, or create a new one to start reviewing traces."
            description="Review queue: empty state description when no queue selected"
          />
        }
      />
    );
  } else if (openItemId && openItem) {
    const assignedToAnotherReviewer = !isAvailableForReview(openItem);
    const openCustomViewCreation =
      canEdit && experimentId
        ? () =>
            window.open(
              getReviewQueueCreateCustomViewUrl({ experimentId, traceId: openItem.item_id, currentSearch }),
              '_blank',
              'noopener,noreferrer',
            )
        : undefined;
    // The saved views load only here, so the queue list never waits on custom-view code. The boundary
    // sits above the keyed FocusedReview: its skeleton shows before any answer can be typed, and the
    // provider (with the chosen view) stays mounted across items.
    rightContent = (
      <React.Suspense fallback={<TableSkeleton lines={8} />}>
        <LazyExperimentCustomViewDefinitionProvider experimentId={experimentId}>
          <FocusedReview
            // Remount per trace so answer state never bleeds across traces.
            key={myReviewsSelected ? getPersonalReviewItemKey(openItem) : openItem.item_id}
            item={openItem}
            items={orderedTraces}
            schemas={questionSchemas}
            completedBy={reviewer}
            // Treat an unresolved reviewer like an in-flight write so the complete /
            // decline controls stay disabled until `completed_by` is trustworthy.
            isSettingStatus={isSettingStatus || !reviewerResolved}
            canReview={
              !assignedToAnotherReviewer && (myReviewsSelected ? !authAvailable || canEdit : canReviewSelectedQueue)
            }
            assignedToAnotherReviewer={assignedToAnotherReviewer}
            isAvailableForReview={isAvailableForReview}
            traceViewDisplayMode={traceViewDisplayMode}
            onTraceViewDisplayModeChange={setTraceViewDisplayMode}
            onCreateCustomView={openCustomViewCreation}
            onAssignSelf={myReviewsSelected || assignedToAnotherReviewer ? undefined : handleAssignSelf}
            isAssigningSelf={isUpdatingQueue}
            onBack={() => setOpenItemId(null)}
            onSelect={(itemId) => setOpenItemId(itemId)}
            onSetStatus={setOpenStatus}
            getItemKey={myReviewsSelected ? getPersonalReviewItemKey : undefined}
            headerAccessory={myReviewsSelected ? <ReviewSourceFilter {...personalSourceFilter} /> : undefined}
            allReviewedMessage={
              myReviewsSelected && effectiveReviewSource === ALL_REVIEW_SOURCES
                ? intl.formatMessage({
                    defaultMessage: 'All your review items have been reviewed!',
                    description: 'Personal review completion message across every source queue',
                  })
                : undefined
            }
            resolveNextPendingItem={resolveNextPendingItem}
          />
        </LazyExperimentCustomViewDefinitionProvider>
      </React.Suspense>
    );
  } else if (activeItemsLoading) {
    rightContent = <TableSkeleton lines={5} />;
  } else {
    rightContent = (
      <ReviewQueueList
        // Remount per queue so the trace selection (and expanded/collapsed
        // groups) reset instead of leaking stale target ids across queues.
        key={myReviewsSelected ? 'my-reviews' : selectedQueue?.queue_id}
        title={
          myReviewsSelected
            ? displayUser(reviewer, intl)
            : selectedQueue?.queue_type === 'USER'
              ? displayUser(selectedQueue.name, intl)
              : selectedQueue?.name
        }
        questionCount={questionSchemas.length}
        items={orderedTraces}
        onOpen={(item) => setOpenItemId(myReviewsSelected ? getPersonalReviewItemKey(item) : item.item_id)}
        nowMs={nowMs}
        latestQuestionCreatedAtMs={latestQuestionCreatedAtMs}
        latestQuestionCreatedAtMsByQueueId={myReviewsSelected ? latestQuestionCreatedAtMsByQueueId : undefined}
        unavailableSourceNames={myReviewsSelected ? personalReview.failedSourceNames : undefined}
        onRemoveItems={
          selectedQueue && canRemoveItemsFromSelectedQueue
            ? async (itemIds) => {
                try {
                  await removeItemsFromReviewQueueAsync({ queue_id: selectedQueue.queue_id, item_ids: itemIds });
                } catch (e) {
                  Utils.displayGlobalErrorNotification(
                    intl.formatMessage(
                      {
                        defaultMessage: 'Could not remove traces: {error}',
                        description: 'Review queue: error toast when removing traces from a queue fails',
                      },
                      { error: e instanceof Error ? e.message : String(e) },
                    ),
                  );
                  // Re-throw so the list keeps the selection for a retry.
                  throw e;
                }
              }
            : undefined
        }
        isRemovingItems={isRemovingItems}
        queueReviewers={
          !myReviewsSelected && selectedQueue?.queue_type === 'CUSTOM' ? (selectedQueue.users ?? []) : undefined
        }
        canAssignItems={canManageSelectedQueue}
        isAvailableForReview={isAvailableForReview}
        // Gear menu: "Manage queue" (settings) only for editable CUSTOM queues;
        // "Delete queue" is separate — a manager can delete a USER queue too.
        // Copying a share link is permission-free.
        onCopyLink={selectedQueue ? copyQueueLink : undefined}
        onManageQueue={
          selectedQueue && canManageSelectedQueue ? () => setEditingQueueId(selectedQueue.queue_id) : undefined
        }
        onDeleteQueue={
          selectedQueue && canDeleteSelectedQueue ? () => setConfirmDeleteQueueId(selectedQueue.queue_id) : undefined
        }
        onGoToTraces={
          selectedQueue && experimentId
            ? () =>
                window.open(
                  `/#${Routes.getExperimentPageTracesTabRoute(experimentId)}`,
                  '_blank',
                  'noopener,noreferrer',
                )
            : undefined
        }
        getItemKey={myReviewsSelected ? getPersonalReviewItemKey : undefined}
        getSourceLabel={
          myReviewsSelected
            ? (item) => personalReview.sourceQueues.find((queue) => queue.queue_id === item.queue_id)?.name
            : undefined
        }
        sourceFilter={myReviewsSelected ? personalSourceFilter : undefined}
      />
    );
  }

  return (
    <div
      css={{
        display: 'flex',
        flexDirection: 'column',
        height: '100%',
        minHeight: 0,
        paddingRight: 'var(--db-space-4)',
        paddingBottom: 'var(--db-space-4)',
      }}
    >
      <div css={{ display: 'flex', flex: 1, minHeight: 0, overflow: inFocusMode ? 'visible' : 'hidden' }}>
        {inFocusMode ? (
          <div
            css={{
              width: '100%',
              height: '100%',
              minHeight: 0,
              overflow: 'visible',
              display: 'flex',
              flexDirection: 'column',
            }}
          >
            {rightContent}
          </div>
        ) : (
          <ModelTraceExplorerResizablePane
            initialRatio={0.26}
            paneWidth={paneWidth}
            setPaneWidth={setPaneWidth}
            leftMinWidth={260}
            rightMinWidth={480}
            leftChild={
              <div css={{ width: '100%', height: '100%', minHeight: 0, overflow: 'hidden' }}>
                <ReviewQueueSidebar
                  queues={reviewQueues}
                  search={queueSearch}
                  onSearchChange={setQueueSearch}
                  selectedQueueId={selectedQueueId}
                  canManage={canManage}
                  canEdit={canEdit}
                  canCreateQueue={canEdit}
                  reviewer={reviewer}
                  onSelect={selectQueue}
                  myReviewsSelected={myReviewsSelected}
                  onSelectMyReviews={selectMyReviews}
                  onNewQueue={() => setCreateOpen(true)}
                  onManageQuestions={() => setManageOpen(true)}
                />
              </div>
            }
            rightChild={
              <div
                css={{
                  width: '100%',
                  height: '100%',
                  minHeight: 0,
                  overflow: 'hidden',
                  display: 'flex',
                  flexDirection: 'column',
                  paddingLeft: 'var(--db-space-4)',
                  borderLeft: '1px solid var(--db-border-base)',
                }}
              >
                {rightContent}
              </div>
            }
          />
        )}
      </div>

      {manageOpen && experimentId && (
        <ManageQuestionsModal experimentId={experimentId} onClose={() => setManageOpen(false)} />
      )}

      {createOpen && experimentId && (
        <CreateReviewQueueModal experimentId={experimentId} onClose={() => setCreateOpen(false)} />
      )}

      {editingQueue && (
        <QueueSettingsModal
          // Remount per queue so the inputs re-seed from the new queue.
          key={editingQueue.queue_id}
          queue={editingQueue}
          canManage={canManage}
          onClose={() => setEditingQueueId(undefined)}
        />
      )}

      {confirmDeleteQueue && (
        <Modal
          componentId="mlflow.experiment-review-queue.delete-queue-confirm"
          visible
          title={<FormattedMessage defaultMessage="Delete queue?" description="Delete review queue: confirm title" />}
          okText={<FormattedMessage defaultMessage="Delete" description="Delete review queue: confirm button" />}
          okButtonProps={{ danger: true }}
          confirmLoading={isDeletingQueue}
          cancelText={<FormattedMessage defaultMessage="Cancel" description="Delete review queue: cancel button" />}
          cancelButtonProps={{ disabled: isDeletingQueue }}
          onOk={async () => {
            try {
              await handleDeleteQueue(confirmDeleteQueue.queue_id);
              // Close only after the delete lands, so a failure keeps the dialog
              // open for retry instead of looking like a silent no-op.
              setConfirmDeleteQueueId(undefined);
            } catch (e) {
              Utils.displayGlobalErrorNotification(
                intl.formatMessage(
                  {
                    defaultMessage: 'Could not delete queue: {error}',
                    description: 'Review queue: error toast when deleting a queue fails',
                  },
                  { error: e instanceof Error ? e.message : String(e) },
                ),
              );
            }
          }}
          onCancel={() => {
            // Ignore dismissals while a delete is in flight.
            if (!isDeletingQueue) {
              setConfirmDeleteQueueId(undefined);
            }
          }}
        >
          <FormattedMessage
            defaultMessage='Permanently delete "{name}" and remove its traces from review? This cannot be undone.'
            description="Delete review queue: confirm body"
            values={{
              name:
                confirmDeleteQueue.queue_type === 'USER'
                  ? displayUser(confirmDeleteQueue.name, intl)
                  : confirmDeleteQueue.name,
            }}
          />
        </Modal>
      )}
    </div>
  );
};

export default ExperimentReviewQueuePage;
