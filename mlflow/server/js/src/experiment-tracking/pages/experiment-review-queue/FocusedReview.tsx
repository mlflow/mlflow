import React, { lazy, useLayoutEffect, useMemo, useRef, useState } from 'react';

import {
  Alert,
  Button,
  CheckIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  CloseSmallIcon,
  DesignSystemEventProviderAnalyticsEventTypes,
  DesignSystemEventProviderComponentTypes,
  Drawer,
  Empty,
  FormUI,
  Input,
  TableSkeleton,
  Tooltip,
  Typography,
  useDesignSystemEventComponentCallbacks,
} from '@databricks/design-system';
import {
  ModelTraceExplorer,
  ModelTraceExplorerPreferencesProvider,
  useGetTracesById,
  type ModelTraceExplorerDisplayMode,
} from '@databricks/web-shared/model-trace-explorer';
import { GenAIMarkdownRenderer } from '../../../shared/web-shared/genai-markdown-renderer';
import { FormattedMessage, useIntl } from 'react-intl';

import { shouldEnableReviewQueueManagedParity } from '../../../common/utils/FeatureUtils';
import Utils from '../../../common/utils/Utils';
import { LabelSchemaInputRenderer } from '../../components/label-schemas';
import type { LabelSchema, LabelSchemaValue } from '../../components/label-schemas';
import { useCreateReviewAssessmentMutation } from './hooks/useCreateReviewAssessmentMutation';
import { useTraceAssessmentsQuery } from './hooks/useTraceAssessmentsQuery';
import {
  buildPrefilledAnswers,
  buildPrefilledRationales,
  buildPriorAssessmentIds,
  isAnswered,
  validateAnswer,
  type AnswerViolation,
} from './reviewAnswers';
import { StatusTag } from './ReviewQueueList';
import { SegmentedProgressBar } from './SegmentedProgressBar';
import type { ReviewQueueItem, ReviewStatus } from './types';

import { MARKDOWN_RENDER_SIZE_LIMIT } from '../../../shared/web-shared/model-trace-explorer/constants';

const CID = 'mlflow.experiment-review-queue.focused-review';

// Custom views pull in @a2ui (ESM-only); keep them off the review page's static module graph.
const LazyReviewQueueCustomViewSelector = lazy(() =>
  import('./ReviewQueueCustomViewContent').then((module) => ({ default: module.ReviewQueueCustomViewSelector })),
);
const LazyReviewQueueCustomViewRenderer = lazy(() =>
  import('./ReviewQueueCustomViewContent').then((module) => ({ default: module.ReviewQueueCustomViewRenderer })),
);

/** Try to parse `raw` as JSON; returns the pretty-printed string + a flag. */
const tryParseJson = (raw: string): { text: string; isJson: boolean } => {
  try {
    return { text: JSON.stringify(JSON.parse(raw), null, 2), isJson: true };
  } catch {
    return { text: raw, isJson: false };
  }
};

/**
 * Renders trace content with the same protections as the trace explorer:
 * 1. JSON → rendered as a syntax-highlighted code block (no markdown misparse)
 * 2. Content > 1 MB → plain-text fallback (prevents browser freeze)
 * 3. Everything else → markdown via GenAIMarkdownRenderer
 */
const TraceContentBubble = ({ content, variant }: { content: string; variant: 'input' | 'output' }) => {
  const { text, isJson } = tryParseJson(content);

  const isInput = variant === 'input';
  const wrapperCss = isInput
    ? {
        maxWidth: '50%',
        padding: 'var(--db-space-2)',
        backgroundColor: 'var(--db-accent-surface-subtle)',
        borderRadius: 'var(--db-shape-container-small)',
        fontSize: 'var(--db-font-size-sm)',
        wordBreak: 'break-word' as const,
        '& pre[class*="prism"]': { padding: 'var(--db-space-2) var(--db-space-4)' },
      }
    : {
        padding: 'var(--db-space-4)',
        backgroundColor: 'var(--db-surface-base)',
        borderRadius: 'var(--db-shape-container-small)',
        fontSize: 'var(--db-font-size-sm)',
        lineHeight: 1.6,
        wordBreak: 'break-word' as const,
        '& pre[class*="prism"]': { padding: 'var(--db-space-2) var(--db-space-4)' },
      };

  const body = (() => {
    if (text.length > MARKDOWN_RENDER_SIZE_LIMIT) {
      return (
        <pre
          css={{
            margin: 0,
            whiteSpace: 'pre-wrap',
            wordBreak: 'break-all',
            maxHeight: 400,
            overflow: 'auto',
            fontSize: 'var(--db-font-size-sm)',
          }}
        >
          {text.slice(0, 10_000)}
        </pre>
      );
    }
    if (isJson) {
      return (
        <pre
          css={{
            margin: 0,
            whiteSpace: 'pre-wrap',
            wordBreak: 'break-word',
            fontSize: 'var(--db-font-size-sm)',
            fontFamily: 'var(--db-mono-font-family)',
          }}
        >
          {text}
        </pre>
      );
    }
    return <GenAIMarkdownRenderer compact={isInput}>{text}</GenAIMarkdownRenderer>;
  })();

  if (isInput) {
    return (
      <div css={{ display: 'flex', justifyContent: 'flex-end' }}>
        <div css={wrapperCss}>{body}</div>
      </div>
    );
  }
  return <div css={wrapperCss}>{body}</div>;
};

/**
 * Focused-review surface, three panels:
 *   left   — condensed queue rail (switch which trace is in focus)
 *   middle — trace summary
 *   right  — the queue's questions (label-schema widgets)
 *
 * Answering a question writes a trace assessment: a `FEEDBACK` schema
 * produces a feedback assessment, an `EXPECTATION` schema an expectation
 * assessment (see `useCreateReviewAssessmentMutation`). Marking the trace
 * `complete` / `declined` records the per-(queue, trace) shared-pool status
 * with `completedBy` attribution; reopening clears it.
 */
export const FocusedReview = ({
  item,
  items,
  schemas,
  completedBy,
  isSettingStatus,
  canReview,
  assignedToAnotherReviewer,
  isAvailableForReview,
  traceViewDisplayMode = 'default',
  onTraceViewDisplayModeChange,
  onCreateCustomView,
  onAssignSelf,
  isAssigningSelf,
  onBack,
  onSelect,
  onSetStatus,
  getItemKey = (value) => value.item_id,
  headerAccessory,
  allReviewedMessage,
  resolveNextPendingItem,
}: {
  item: ReviewQueueItem;
  items: ReviewQueueItem[];
  schemas: LabelSchema[];
  /** Reviewer identifier recorded on completion; `default` in no-auth OSS. */
  completedBy: string;
  /** True while a status write is in flight (disables the actions). */
  isSettingStatus: boolean;
  /** Whether the reviewer may submit reviews; when false the inputs/actions are view-only. */
  canReview: boolean;
  /** Selected trace-content view, owned by the host so it survives item navigation. */
  traceViewDisplayMode?: ModelTraceExplorerDisplayMode;
  /** Enables the saved custom-view picker when set. */
  onTraceViewDisplayModeChange?: (mode: ModelTraceExplorerDisplayMode) => void;
  /** Opens custom-view authoring for this trace; omitted when the user can't create views. */
  onCreateCustomView?: () => void;
  /** Self-assign action; shown to a manager viewing a queue they aren't in. */
  onAssignSelf?: () => void;
  assignedToAnotherReviewer?: boolean;
  isAvailableForReview?: (item: ReviewQueueItem) => boolean;
  isAssigningSelf?: boolean;
  onBack: () => void;
  onSelect: (itemId: string) => void;
  onSetStatus: (status: ReviewStatus) => Promise<void>;
  /** Stable navigation key; personal review uses queue + trace because a trace can be in multiple queues. */
  getItemKey?: (item: ReviewQueueItem) => string;
  /** Optional control shown beside Exit review, such as the personal source picker. */
  headerAccessory?: React.ReactNode;
  /** Personal aggregate completion message; single queues keep the default. */
  allReviewedMessage?: string;
  /** Re-check pending rows before advancing after a shared-queue status write. */
  resolveNextPendingItem?: (candidates: ReviewQueueItem[]) => Promise<{ nextItemKey?: string }>;
}) => {
  const intl = useIntl();
  const { createReviewAssessmentAsync } = useCreateReviewAssessmentMutation();

  // Telemetry: count reviews (feedback) submitted from the UI. Fired after the
  // assessment writes succeed, so failed submits don't inflate the metric.
  const feedbackEvents = useMemo(() => [DesignSystemEventProviderAnalyticsEventTypes.OnClick], []);
  const feedbackSubmittedEventContext = useDesignSystemEventComponentCallbacks({
    componentType: DesignSystemEventProviderComponentTypes.Button,
    componentId: `${CID}.feedback-submitted`,
    analyticsEvents: feedbackEvents,
  });

  // The trace's input/output for the middle panel. The full trace (spans,
  // timeline, etc.) is available on demand through the drawer.
  const { data: traceData, isLoading: traceLoading } = useGetTracesById([item.item_id]);
  const trace = traceData[0];
  const [showFullTrace, setShowFullTrace] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const submitInFlight = useRef(false);
  const hasLeftReview = useRef(false);
  useLayoutEffect(() => {
    hasLeftReview.current = false;
    return () => {
      hasLeftReview.current = true;
    };
  }, []);

  const navigateFromReview = (itemKey?: string) => {
    hasLeftReview.current = true;
    if (itemKey) {
      onSelect(itemKey);
    } else {
      onBack();
    }
  };
  const requestPreview = trace?.info?.request_preview;
  const responsePreview = trace?.info?.response_preview;
  const hasIO = Boolean(requestPreview || responsePreview);
  const showCustomView = Boolean(onTraceViewDisplayModeChange) && traceViewDisplayMode === 'custom';
  // A rendered custom view pads and scrolls its own content; a second scroller around it would clip it.
  const isCustomViewRendered = showCustomView && !traceLoading && Boolean(trace);

  // Prefill the widgets from the trace's existing assessments; edits overlay
  // the prefill so the query result never clobbers what the reviewer typed.
  // Scope prior answers to this reviewer's own source so the prefill and the
  // supersede target are never another reviewer's answer.
  const { priorAnswers, isFetching: priorAnswersFetching } = useTraceAssessmentsQuery({
    traceId: item.item_id,
    sourceId: completedBy,
  });
  const prefilled = useMemo(() => buildPrefilledAnswers(priorAnswers, schemas), [priorAnswers, schemas]);
  const prefilledRationales = useMemo(() => buildPrefilledRationales(priorAnswers, schemas), [priorAnswers, schemas]);
  // Each question's prior assessment id (this reviewer's), so a re-submit
  // supersedes it instead of writing a duplicate.
  const priorAssessmentIds = useMemo(() => buildPriorAssessmentIds(priorAnswers, schemas), [priorAnswers, schemas]);
  const [edited, setEdited] = useState<Record<string, LabelSchemaValue>>({});
  const [editedRationales, setEditedRationales] = useState<Record<string, string>>({});

  const valueFor = (name: string): LabelSchemaValue => (name in edited ? edited[name] : prefilled[name]);
  const setAnswer = (name: string, value: LabelSchemaValue) => setEdited((prev) => ({ ...prev, [name]: value }));
  const rationaleFor = (name: string): string =>
    name in editedRationales ? editedRationales[name] : (prefilledRationales[name] ?? '');
  const setRationale = (name: string, value: string) => setEditedRationales((prev) => ({ ...prev, [name]: value }));

  const isManagedParityEnabled = shouldEnableReviewQueueManagedParity();
  const violationFor = (schema: LabelSchema, value: LabelSchemaValue) =>
    isManagedParityEnabled ? validateAnswer(schema.input, value) : undefined;
  // Submit stays disabled while any answer breaks its question's constraints.
  const hasViolation = schemas.some((s) => violationFor(s, valueFor(s.name)) !== undefined);
  const violationMessage = (violation: AnswerViolation) => {
    if (violation.kind === 'min') {
      return intl.formatMessage(
        {
          defaultMessage: 'Must be at least {min}.',
          description: 'Review focused view: a numeric answer is below the question minimum',
        },
        { min: violation.min },
      );
    }
    if (violation.kind === 'max') {
      return intl.formatMessage(
        {
          defaultMessage: 'Must be at most {max}.',
          description: 'Review focused view: a numeric answer is above the question maximum',
        },
        { max: violation.max },
      );
    }
    if (violation.kind === 'maxLength') {
      return intl.formatMessage(
        {
          defaultMessage: 'Must be at most {maxLength} characters.',
          description: 'Review focused view: a text answer is longer than the question allows',
        },
        { maxLength: violation.maxLength },
      );
    }
    if (violation.kind === 'invalidType') {
      return intl.formatMessage({
        defaultMessage: 'Enter a valid answer.',
        description: 'Review focused view: an answer does not match the question type',
      });
    }
    return intl.formatMessage({
      defaultMessage: 'Select a valid option.',
      description: 'Review focused view: a categorical answer is not one of the question options',
    });
  };

  // A completed trace stays editable: the reviewer can revise their answers and
  // re-save without the trace leaving the "done" bucket (mirrors the review app,
  // where there is no reopen — you just edit a completed item). A declined trace
  // has no answers to edit, so it stays locked; "Reopen" is the way back to it.
  const isComplete = item.status === 'COMPLETE';
  const isDeclined = item.status === 'DECLINED';
  const isTerminal = isComplete || isDeclined;
  // Whether the reviewer has touched any answer/rationale this session. The
  // "Save changes" path on a completed trace only writes when there's an edit,
  // so a no-op click doesn't re-supersede identical assessments. (A fresh submit
  // doesn't need this — a reopened trace can be re-completed straight from prefill.)
  const hasEdits = Object.keys(edited).length > 0 || Object.keys(editedRationales).length > 0;
  // A queue whose only question is a single Pass/Fail (no rationale) submits as
  // soon as the reviewer picks an answer — no Submit click needed.
  const autoSubmitSchema =
    schemas.length === 1 && schemas[0].input.pass_fail && !schemas[0].enable_comment ? schemas[0] : null;
  // For the auto-submit case the Submit button is redundant while the answer is
  // still empty (picking it submits). Show it again once there's a value, so a
  // reopened trace or a failed auto-submit still has an explicit re-submit path.
  const autoSubmitValue = autoSubmitSchema ? valueFor(autoSubmitSchema.name) : undefined;
  const hideSubmit = autoSubmitSchema != null && (autoSubmitValue === undefined || autoSubmitValue === null);

  // Submit writes one assessment per answered question; completing with zero
  // answers would mark the trace done while recording nothing, so the button
  // stays disabled until at least one question has a value. This reads the
  // committed answer state (edited/prefilled) and intentionally ignores the
  // auto-submit `answerOverrides`: those only flow through the auto-submit path
  // (single Pass/Fail), which submits directly and hides this button, so the two
  // never gate the same interaction.
  const answeredCount = useMemo(
    () => schemas.filter((s) => isAnswered(s.name in edited ? edited[s.name] : prefilled[s.name])).length,
    [schemas, edited, prefilled],
  );

  // A question the reviewer already answered can't be retracted to empty: the
  // data model has no empty value for expectations and no single-answer delete,
  // so a cleared question is silently dropped on save (its prior assessment stays
  // live). Block the save in that state, so the reviewer must re-enter a value or
  // keep the previous one rather than see a misleading "saved" over stale data.
  const hasClearedPriorAnswer = useMemo(
    () =>
      schemas.some(
        (s) => isAnswered(prefilled[s.name]) && !isAnswered(s.name in edited ? edited[s.name] : prefilled[s.name]),
      ),
    [schemas, edited, prefilled],
  );

  // Position in the queue + adjacent traces for prev/next navigation.
  const currentKey = getItemKey(item);
  const currentIndex = items.findIndex((candidate) => getItemKey(candidate) === currentKey);
  const prevItemId = currentIndex > 0 ? getItemKey(items[currentIndex - 1]) : undefined;
  const nextItemId =
    currentIndex !== -1 && currentIndex < items.length - 1 ? getItemKey(items[currentIndex + 1]) : undefined;

  // Progress across the queue: terminal (complete/declined) traces are reviewed.
  const reviewedCount = items.filter((i) => i.status === 'COMPLETE' || i.status === 'DECLINED').length;
  const totalCount = items.length;
  const percentage = totalCount > 0 ? Math.round((reviewedCount / totalCount) * 100) : 0;
  // Preserve one segment per trace while it stays readable, then switch to a continuous bar.
  const filledColor = 'var(--db-accent-surface)';
  const remainingColor = 'var(--db-accent-surface-subtle)';
  const maxSegments = 20;
  const progressBarItems =
    totalCount > maxSegments
      ? [{ color: filledColor }, { color: remainingColor }]
      : Array.from({ length: totalCount }, (_, index) => ({
          color: index < reviewedCount ? filledColor : remainingColor,
        }));

  // The next still-pending trace after the current one, wrapping around.
  const pendingCandidates = items
    .slice(currentIndex + 1)
    .concat(items.slice(0, Math.max(currentIndex, 0)))
    .filter(
      (candidate) =>
        getItemKey(candidate) !== currentKey &&
        candidate.status === 'PENDING' &&
        (isAvailableForReview?.(candidate) ?? true),
    );
  const nextPendingItemId = pendingCandidates[0] ? getItemKey(pendingCandidates[0]) : undefined;

  const showSubmitError = (e: unknown) =>
    Utils.displayGlobalErrorNotification(
      intl.formatMessage(
        {
          defaultMessage: 'Could not save your review: {error}',
          description: 'Review focused view: error toast when saving a review fails',
        },
        { error: e instanceof Error ? e.message : String(e) },
      ),
    );

  const submitAnswersAndComplete = async (answerOverrides?: Record<string, LabelSchemaValue>) => {
    // The supersede ids are derived from the prior-answers query, so submitting
    // against a still-refetching snapshot (e.g. reopen-and-resubmit before the
    // post-write refetch lands) could miss the prior and leave two live
    // assessments for one question. Wait for the query to settle first.
    if (priorAnswersFetching || submitInFlight.current) {
      return;
    }
    // Auto-submit passes the just-picked value directly, since the answer state
    // set in the same click hasn't flushed yet.
    const effectiveValue = (name: string): LabelSchemaValue =>
      answerOverrides && name in answerOverrides ? answerOverrides[name] : valueFor(name);
    // Defense in depth (the Submit button is already disabled in this state):
    // never write when a previously-answered question has been cleared. Clearing
    // has no value to record, and the cleared question would otherwise be silently
    // skipped below, leaving its stale prior assessment live. This uses
    // `effectiveValue` (folding in the auto-submit `answerOverrides`) while the
    // button gates on `hasClearedPriorAnswer` via `valueFor`; the two can't
    // disagree, because `answerOverrides` only ever carries a just-picked
    // (answered) value, so this guard never fires on a question the button
    // considered answered.
    if (schemas.some((s) => isAnswered(prefilled[s.name]) && !isAnswered(effectiveValue(s.name)))) {
      return;
    }
    // Defense in depth, like the guard above: never write an answer that breaks its question's constraints.
    if (schemas.some((s) => violationFor(s, effectiveValue(s.name)) !== undefined)) {
      return;
    }
    // Every answered question is (re)written here; an unchanged answer
    // re-supersedes its prior rather than being skipped.
    const answered = schemas.filter((s) => isAnswered(effectiveValue(s.name)));
    // Defensive: the Submit button is disabled with no answers, but never
    // record an empty completion if this is somehow reached.
    if (answered.length === 0) {
      return;
    }
    submitInFlight.current = true;
    setIsSubmitting(true);
    try {
      // Keep the review locked until every write settles, including on partial failure.
      const results = await Promise.allSettled(
        answered.map((s) =>
          createReviewAssessmentAsync({
            traceId: item.item_id,
            name: s.name,
            assessmentKind: s.type === 'EXPECTATION' ? 'expectation' : 'feedback',
            value: effectiveValue(s.name) as Exclude<LabelSchemaValue, null | undefined>,
            sourceId: completedBy,
            rationale: s.enable_comment ? rationaleFor(s.name).trim() || undefined : undefined,
            overrides: priorAssessmentIds[s.name],
          }),
        ),
      );
      const failure = results.find((result) => result.status === 'rejected');
      if (failure?.status === 'rejected') {
        throw failure.reason;
      }
      // Telemetry: a review (feedback) was submitted from the UI. Covers the
      // explicit Submit, the single Pass/Fail auto-submit, and the edit-in-place
      // re-save — all of which land here after the writes succeed.
      feedbackSubmittedEventContext.onClick(undefined);
      // Editing an already-complete trace: the answers above are re-written
      // (superseding the priors), but the trace stays COMPLETE and we keep the
      // reviewer on it. Re-saving an edit must not flip it back to PENDING / the
      // to-do list, and its `completed_by`/`completed_time_ms` attribution stands.
      // A global toast confirms the save without reflowing the action buttons.
      if (isComplete) {
        Utils.displayGlobalInfoNotification(
          intl.formatMessage({
            defaultMessage: 'Changes saved',
            description: 'Review focused view: confirmation that edited answers were saved',
          }),
        );
        return;
      }
      await onSetStatus('COMPLETE');
      const checked = await resolveNextPendingItem?.(pendingCandidates).catch(() => undefined);
      if (hasLeftReview.current) {
        return;
      }
      // Keep the reviewer moving: jump to the next still-pending trace, or
      // return to the queue list once everything has been reviewed.
      const nextItemKey = checked ? checked.nextItemKey : nextPendingItemId;
      if (nextItemKey) {
        onSelect(nextItemKey);
      } else {
        Utils.displayGlobalInfoNotification(
          allReviewedMessage ??
            intl.formatMessage({
              defaultMessage: 'All items in this queue have been reviewed!',
              description: 'Review focused view: toast shown when all queue items are reviewed',
            }),
        );
        onBack();
      }
    } catch (e) {
      showSubmitError(e);
    } finally {
      submitInFlight.current = false;
      setIsSubmitting(false);
    }
  };

  const handleSetStatus = async (status: ReviewStatus) => {
    try {
      await onSetStatus(status);
    } catch (e) {
      showSubmitError(e);
    }
  };

  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: 'var(--db-space-4)', height: '100%' }}>
      <div
        css={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          gap: 'var(--db-space-2)',
        }}
      >
        {headerAccessory}
        <StatusTag status={item.status} />
        <div
          css={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'flex-end',
            gap: 'var(--db-space-2)',
            marginLeft: 'auto',
          }}
        >
          <div css={{ display: 'flex', alignItems: 'center', gap: 'var(--db-space-2)' }}>
            <Typography.Text bold css={{ flexShrink: 0 }}>
              <FormattedMessage
                defaultMessage="{reviewed} of {total} reviewed ({percentage}%)"
                description="Review focused view: queue progress summary"
                values={{ reviewed: reviewedCount, total: totalCount, percentage }}
              />
            </Typography.Text>
            <SegmentedProgressBar
              items={progressBarItems}
              percentage={totalCount > maxSegments ? percentage : undefined}
              css={{ width: 240, height: 'var(--db-size-3)' }}
            />
          </div>
          <div css={{ display: 'flex', gap: 'var(--db-space-2)' }}>
            <Button
              componentId={`${CID}.prev`}
              icon={<ChevronLeftIcon />}
              disabled={!prevItemId}
              aria-label={intl.formatMessage({
                defaultMessage: 'Previous trace',
                description: 'Review focused view: previous-trace button',
              })}
              onClick={() => prevItemId && navigateFromReview(prevItemId)}
            />
            <Button
              componentId={`${CID}.next`}
              icon={<ChevronRightIcon />}
              disabled={!nextItemId}
              aria-label={intl.formatMessage({
                defaultMessage: 'Next trace',
                description: 'Review focused view: next-trace button',
              })}
              onClick={() => nextItemId && navigateFromReview(nextItemId)}
            />
            <Button
              componentId={`${CID}.next-unreviewed`}
              disabled={!nextPendingItemId}
              onClick={() => nextPendingItemId && navigateFromReview(nextPendingItemId)}
              endIcon={<ChevronRightIcon />}
            >
              <FormattedMessage
                defaultMessage="Next unreviewed"
                description="Review focused view: jump to the next pending trace"
              />
            </Button>
            {isManagedParityEnabled ? (
              <Button componentId={`${CID}.close`} onClick={() => navigateFromReview()}>
                <FormattedMessage
                  defaultMessage="Close review"
                  description="Review focused view: close the review and return to the queue list"
                />
              </Button>
            ) : (
              <Tooltip
                componentId={`${CID}.exit-tooltip`}
                content={intl.formatMessage({
                  defaultMessage: 'Exit review',
                  description: 'Review focused view: exit review button',
                })}
              >
                <Button
                  componentId={`${CID}.back`}
                  type="tertiary"
                  icon={<CloseSmallIcon />}
                  aria-label={intl.formatMessage({
                    defaultMessage: 'Exit review',
                    description: 'Review focused view: exit review button',
                  })}
                  onClick={() => navigateFromReview()}
                />
              </Tooltip>
            )}
          </div>
        </div>
      </div>

      <div css={{ display: 'flex', gap: 48, flex: 1, minHeight: 0 }}>
        {/* Trace input / output (full trace available via the drawer) */}
        <div
          css={{
            flex: 1,
            minWidth: 0,
            backgroundColor: 'var(--db-surface-subtle)',
            borderRadius: 'var(--db-shape-container-small)',
            overflow: 'hidden',
            display: 'flex',
            flexDirection: 'column',
          }}
        >
          <div
            css={{
              padding: 'var(--db-space-2) var(--db-space-4) 0',
              flexShrink: 0,
              display: 'flex',
              alignItems: 'center',
              gap: 'var(--db-space-2)',
            }}
          >
            {onTraceViewDisplayModeChange && (
              <React.Suspense fallback={null}>
                <LazyReviewQueueCustomViewSelector
                  value={traceViewDisplayMode}
                  onValueChange={onTraceViewDisplayModeChange}
                  isCustomViewEnabled
                  // The authoring deep link targets THIS trace, so only offer it once the trace loaded.
                  onCreateCustomView={trace ? onCreateCustomView : undefined}
                />
              </React.Suspense>
            )}
            <div css={{ marginLeft: 'auto' }}>
              <Typography.Link
                componentId={`${CID}.view-full-trace`}
                disabled={!trace}
                onClick={() => setShowFullTrace(true)}
              >
                <FormattedMessage
                  defaultMessage="View full trace"
                  description="Review focused view: open the full trace explorer"
                />
              </Typography.Link>
            </div>
          </div>
          <div
            css={{
              flex: 1,
              minHeight: 0,
              overflow: isCustomViewRendered ? 'hidden' : 'auto',
              padding: isCustomViewRendered ? 0 : 'var(--db-space-4)',
              display: 'flex',
              flexDirection: 'column',
              gap: 'var(--db-space-4)',
            }}
          >
            {traceLoading ? (
              <TableSkeleton lines={8} />
            ) : showCustomView ? (
              trace ? (
                <React.Suspense fallback={<TableSkeleton lines={8} />}>
                  {/* Credited like the queue answers, and held while the reviewer identity resolves (isSettingStatus). */}
                  <LazyReviewQueueCustomViewRenderer
                    modelTrace={trace}
                    enableFeedback={canReview && !isSettingStatus}
                    feedbackSourceId={completedBy}
                  />
                </React.Suspense>
              ) : (
                <Empty
                  description={
                    <FormattedMessage
                      defaultMessage="The full trace could not be loaded for this custom view."
                      description="Review focused view: custom view unavailable because the trace failed to load"
                    />
                  }
                />
              )
            ) : !hasIO ? (
              <Empty
                description={
                  <FormattedMessage
                    defaultMessage="No input or output recorded for this trace."
                    description="Review focused view: trace panel empty state when there's no input/output"
                  />
                }
              />
            ) : (
              <>
                {requestPreview && <TraceContentBubble content={requestPreview} variant="input" />}
                {responsePreview && <TraceContentBubble content={responsePreview} variant="output" />}
              </>
            )}
          </div>
        </div>

        {/* Question widgets driven by the queue's label schemas */}
        <div
          css={{
            width: 420,
            flexShrink: 0,
            alignSelf: 'flex-start',
            maxHeight: '100%',
            display: 'flex',
            flexDirection: 'column',
            padding: 'var(--db-space-6)',
            backgroundColor: 'var(--db-surface-base)',
            border: '1px solid var(--db-border-base)',
            borderRadius: 'var(--db-shape-container-small)',
            boxShadow: 'var(--db-elevation-low)',
            overflow: 'hidden',
          }}
        >
          {/* Only the questions scroll. The actions below are a non-scrolling
              sibling, so they stay put (no sticky jiggle) when the list is long;
              when it's short this box shrinks to fit and the actions sit right
              under the last question. */}
          <div
            css={{
              flex: '0 1 auto',
              minHeight: 0,
              overflowY: 'auto',
              display: 'flex',
              flexDirection: 'column',
              gap: 'var(--db-space-6)',
            }}
          >
            {schemas.length === 0 ? (
              <Typography.Hint>
                <FormattedMessage
                  defaultMessage="No questions configured for this queue."
                  description="Review focused view: empty questions state"
                />
              </Typography.Hint>
            ) : (
              schemas.map((schema) => {
                const v = valueFor(schema.name);
                const answered = isAnswered(v);
                const violation = violationFor(schema, v);
                const unansweredColor = priorAnswersFetching ? 'var(--db-border-base)' : 'var(--db-caution-text)';
                return (
                  <div key={schema.schema_id} css={{ display: 'flex', gap: 'var(--db-space-2)' }}>
                    <span
                      aria-hidden="true"
                      data-testid={`${CID}.question-status-${answered ? 'check' : 'dot'}.${schema.schema_id}`}
                      style={{ width: 16, height: 16 }}
                      css={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        color: 'var(--db-positive-text)',
                        flexShrink: 0,
                        marginTop: 2,
                      }}
                    >
                      {answered ? (
                        <CheckIcon css={{ fontSize: 16 }} />
                      ) : (
                        <span
                          css={{
                            width: 'var(--db-size-2)',
                            height: 'var(--db-size-2)',
                            borderRadius: '50%',
                            backgroundColor: unansweredColor,
                          }}
                        />
                      )}
                    </span>
                    <div
                      css={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', gap: 'var(--db-space-1)' }}
                    >
                      <Typography.Text bold>{schema.name}</Typography.Text>
                      {schema.instruction && !schema.input.text && (
                        <Typography.Hint css={{ marginBottom: 'var(--db-space-1)' }}>
                          {schema.instruction}
                        </Typography.Hint>
                      )}
                      <LabelSchemaInputRenderer
                        input={schema.input}
                        value={valueFor(schema.name)}
                        onChange={(changed) => {
                          // The multi-select widget keeps selections it has no option for, so a
                          // prior answer with a removed option could never be deselected.
                          const categorical = schema.input.categorical;
                          const value =
                            isManagedParityEnabled && categorical?.multi_select && Array.isArray(changed)
                              ? changed.filter((option) => categorical.options.includes(option))
                              : changed;
                          setAnswer(schema.name, value);
                          if (
                            canReview &&
                            autoSubmitSchema?.schema_id === schema.schema_id &&
                            !isTerminal &&
                            !isSettingStatus
                          ) {
                            submitAnswersAndComplete({ [schema.name]: value });
                          }
                        }}
                        disabled={isDeclined || !canReview || isSubmitting}
                        componentId={`${CID}.question`}
                        label={schema.name}
                        instruction={schema.instruction}
                      />
                      {violation && !isDeclined && canReview && (
                        <FormUI.Message type="error" message={violationMessage(violation)} />
                      )}
                      {schema.enable_comment && (
                        <Input.TextArea
                          componentId={`${CID}.rationale`}
                          rows={2}
                          value={rationaleFor(schema.name)}
                          onChange={(e) => setRationale(schema.name, e.target.value)}
                          disabled={isDeclined || !canReview || isSubmitting}
                          placeholder={intl.formatMessage({
                            defaultMessage: 'Rationale (optional)',
                            description: 'Review focused view: free-form rationale placeholder',
                          })}
                        />
                      )}
                    </div>
                  </div>
                );
              })
            )}
          </div>

          {/* Actions: fixed at the panel bottom (a non-scrolling sibling, so no
              jiggle), with the questions scrolling above. */}
          <div
            css={{
              flexShrink: 0,
              display: 'flex',
              flexDirection: 'column',
              gap: 'var(--db-space-2)',
              marginTop: 'var(--db-space-6)',
              paddingTop: 'var(--db-space-4)',
              borderTop: '1px solid var(--db-border-base)',
            }}
          >
            {!canReview && (
              <div css={{ display: 'flex', flexDirection: 'column', gap: 'var(--db-space-2)' }}>
                <Alert
                  componentId={`${CID}.not-assigned`}
                  type="info"
                  closable={false}
                  message={
                    assignedToAnotherReviewer
                      ? intl.formatMessage({
                          defaultMessage: 'This item is assigned to another reviewer.',
                          description: 'Review focused view: item is assigned to someone else',
                        })
                      : intl.formatMessage({
                          defaultMessage: "You're not assigned to this queue, so you can't submit reviews here.",
                          description: 'Review focused view: viewing a queue the reviewer is not assigned to',
                        })
                  }
                />
                {onAssignSelf && (
                  <Button
                    componentId={`${CID}.assign-self`}
                    css={{ alignSelf: 'flex-start' }}
                    loading={isAssigningSelf}
                    onClick={onAssignSelf}
                  >
                    <FormattedMessage
                      defaultMessage="Assign myself"
                      description="Review focused view: self-assign to the queue to start reviewing"
                    />
                  </Button>
                )}
              </div>
            )}
            {hasClearedPriorAnswer && !isDeclined && canReview && (
              <Typography.Hint
                css={{ textAlign: 'right', color: 'var(--db-negative-text)' }}
                data-testid={`${CID}.cleared-answer-hint`}
              >
                <FormattedMessage
                  defaultMessage="A cleared answer can't be saved. Enter a value for each question, or keep the previous answer."
                  description="Review focused view: shown when a previously-answered question is cleared, which can't be saved"
                />
              </Typography.Hint>
            )}
            <div css={{ display: 'flex', gap: 'var(--db-space-2)', justifyContent: 'flex-end' }}>
              {/* A terminal trace can be sent back to the to-do list. Declining is
                  no longer offered in the UI (the API still supports it); a pending
                  trace's only action is Submit. */}
              {isTerminal && (
                <Button
                  componentId={`${CID}.reopen`}
                  disabled={isSubmitting || isSettingStatus || !canReview}
                  onClick={() => handleSetStatus('PENDING')}
                >
                  <FormattedMessage
                    defaultMessage="Move to Todo"
                    description="Review focused view: send a completed/declined trace back to the to-do list"
                  />
                </Button>
              )}
              {!hideSubmit && !isDeclined && (
                <Button
                  componentId={`${CID}.complete`}
                  type="primary"
                  disabled={
                    isSubmitting ||
                    isSettingStatus ||
                    !canReview ||
                    answeredCount === 0 ||
                    priorAnswersFetching ||
                    hasClearedPriorAnswer ||
                    hasViolation ||
                    (isComplete && !hasEdits)
                  }
                  loading={isSubmitting || isSettingStatus}
                  onClick={() => submitAnswersAndComplete()}
                >
                  {isComplete ? (
                    <FormattedMessage
                      defaultMessage="Save changes"
                      description="Review focused view: re-save edited answers on an already-complete trace"
                    />
                  ) : (
                    <FormattedMessage
                      defaultMessage="Submit"
                      description="Review focused view: submit answers and mark the trace complete"
                    />
                  )}
                </Button>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Full trace explorer, opened from "View full trace". */}
      <Drawer.Root open={showFullTrace} onOpenChange={(open) => !open && setShowFullTrace(false)}>
        <Drawer.Content
          componentId={`${CID}.full-trace-drawer`}
          title={
            <Typography.Title level={3} withoutMargins>
              {item.item_id}
            </Typography.Title>
          }
          width="60vw"
        >
          {/* ModelTraceExplorer doesn't provide its own preferences context, so the
              JSON/Table render-mode toggle is a no-op without this wrapper (other
              consumers wrap it the same way). It sits outside the `trace` conditional
              so a background refetch (which can momentarily clear `trace`) doesn't
              remount it and reset the user's chosen render mode. */}
          <ModelTraceExplorerPreferencesProvider>
            {trace ? (
              <div css={{ height: '100%' }} onWheel={(e) => e.stopPropagation()}>
                <ModelTraceExplorer modelTrace={trace} initialActiveView="detail" />
              </div>
            ) : (
              <TableSkeleton lines={8} />
            )}
          </ModelTraceExplorerPreferencesProvider>
        </Drawer.Content>
      </Drawer.Root>
    </div>
  );
};
