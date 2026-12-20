import {
  Button,
  ChevronDownIcon,
  CloseIcon,
  DropdownMenu,
  OverflowIcon,
  TrashIcon,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { Toolbar } from '@databricks/design-system/development';
import { compact } from 'lodash';
import { useContext, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { FormattedMessage, useIntl } from 'react-intl';
import {
  createTraceV4LongIdentifier,
  shouldEnableModelTraceComparisonV2,
  type ModelTraceInfoV3,
} from '@databricks/web-shared/model-trace-explorer';
import {
  convertTraceInfoV3ToRunEvalEntry,
  doesTraceSupportV4API,
  GenAITracesTableContext,
} from '@databricks/web-shared/genai-traces-table';
import { ToolbarCollapsibleLabel } from '@databricks/web-shared/traces-table';
// Not re-exported from the genai-traces-table barrel — import from its module.
import { GenAITraceComparisonModal } from '@databricks/web-shared/genai-traces-table/components/GenAITraceComparisonModal';
import { useSearchParamSelector } from '@mlflow/mlflow/src/common/utils/RoutingUtils';
import { type TracesV4TraceActions } from '../hooks/useTracesV4TraceActions';
import {
  BASELINE_TRACE_ID_PARAM,
  CANDIDATE_TRACE_ID_PARAM,
  PAIRWISE_REVIEW_MODE_PARAM,
  TRACE_ID_PARAM,
} from '../hooks/useTracesV4UrlState';

// The comparison drawer supports comparing 2–3 traces at once, matching `GenAITracesTableActions`.
const MIN_COMPARE = 2;
const MAX_COMPARE = 3;

interface TracesV4ActionsButtonProps {
  /** Number of currently-selected traces — shown in the button label. */
  selectionCount: number;
  /** Use the floating toolbar and expose a control that clears the selection. */
  onClearSelection?: () => void;
  onFloatingBarHeightChange?: (height: number) => void;
  // Note: the Databricks build can disable Delete for UC-backed traces; OSS traces are always
  // deletable, so this button has no disabled/disabledReason props and Delete is always enabled.
  onDelete: () => void;
  experimentId: string;
  /** Shared trace-action building blocks powering the "Use for evaluation" group. */
  actions: TracesV4TraceActions;
  /** The full cross-page selection — each carries its `ModelTraceInfoV3`. */
  selectedTraceInfos: ModelTraceInfoV3[];
}

/**
 * Bulk-actions dropdown, shown only when traces are selected. Offers a "Use for evaluation" group
 * (Run scorers, Add to evaluation dataset, Flag for review — each feature-gated via `actions`) above
 * v4's own Delete item. The count is surfaced in the trigger so the user always sees how many traces
 * an action will affect.
 *
 * The eval actions operate on `selectedTraceInfos` — the entire cross-page selection — because the
 * selection store now carries each selected trace's `ModelTraceInfoV3`, not just the on-page rows.
 *
 * Layout mirrors `GenAITracesTableActions`' three sections: Compare on top (enabled for a 2–3 trace
 * selection), the "Use for evaluation" group (Run scorers, Add to evaluation dataset, Flag for review),
 * then an "Edit" group (Edit tags for a single selection, Delete).
 *
 * "Flag for review" routes the selection into a review queue via `actions.AddToReviewQueueDropdown`,
 * a controlled popover anchored on the trigger (mirroring `GenAITracesTableActions`): picking it flips
 * `showReviewQueue`, which swaps the menu for the review-queue picker on the same button.
 */
export const TracesV4ActionsButton = ({
  selectionCount,
  onClearSelection,
  onFloatingBarHeightChange,
  onDelete,
  experimentId,
  actions,
  selectedTraceInfos,
}: TracesV4ActionsButtonProps) => {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  // The new eval runs UI compares exactly two traces in the trace drawer instead of the comparison modal.
  const isComparisonV2Enabled = shouldEnableModelTraceComparisonV2();
  // A constant selection lets this button write params without subscribing to data-router URL changes.
  const [, setSearchParams] = useSearchParamSelector(() => undefined);

  // Match the shared GenAITracesTable menu: mute the group heading and indent its items so
  // "Use for evaluation" reads as a section label, not a disabled row.
  const groupLabelStyles = { color: theme.colors.textSecondary };
  const groupItemStyles = { paddingLeft: theme.spacing.lg };

  const { showAddToEvaluationDatasetModal } = useContext(GenAITracesTableContext);

  // When true, the review-queue picker replaces the menu on the same trigger (v3's pattern).
  const [showReviewQueue, setShowReviewQueue] = useState(false);
  const [showCompare, setShowCompare] = useState(false);
  const { AddToReviewQueueDropdown } = actions;
  const floatingBar = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => {
    const bar = floatingBar.current;
    if (!bar || !onFloatingBarHeightChange) {
      return undefined;
    }
    const measure = () => onFloatingBarHeightChange(Math.ceil(bar.getBoundingClientRect().height));
    measure();
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(measure) : undefined;
    observer?.observe(bar);
    return () => observer?.disconnect();
  }, [onFloatingBarHeightChange]);

  // Run-judges takes bare trace ids; the dataset modal takes eval entries.
  const selectedTraceIds = useMemo(
    () => compact(selectedTraceInfos.map((trace) => trace.trace_id)),
    [selectedTraceInfos],
  );
  const selectedComparisonTraceIds = useMemo(
    () =>
      compact(
        selectedTraceInfos.map((trace) =>
          doesTraceSupportV4API(trace) ? createTraceV4LongIdentifier(trace) : trace.trace_id,
        ),
      ),
    [selectedTraceInfos],
  );
  const selectedEntries = useMemo(
    () => selectedTraceInfos.map((trace) => convertTraceInfoV3ToRunEvalEntry(trace)),
    [selectedTraceInfos],
  );

  // Compare needs 2–3 traces; Edit tags acts on a single trace (both match `GenAITracesTableActions`).
  const canCompare = selectionCount >= MIN_COMPARE && selectionCount <= MAX_COMPARE;
  const canEditTags = selectionCount === 1;
  const canCompareInDrawer = selectedComparisonTraceIds.length === 2;

  const openCompare = () => {
    if (!isComparisonV2Enabled) {
      setShowCompare(true);
      return;
    }
    const [baselineTraceId, candidateTraceId] = selectedComparisonTraceIds;
    setSearchParams((params) => {
      params.set(BASELINE_TRACE_ID_PARAM, baselineTraceId);
      params.set(CANDIDATE_TRACE_ID_PARAM, candidateTraceId);
      params.set(TRACE_ID_PARAM, candidateTraceId);
      params.delete(PAIRWISE_REVIEW_MODE_PARAM);
      params.delete('spanId');
      return params;
    });
  };
  const editTags = () => {
    const [trace] = selectedTraceInfos;
    if (trace) {
      actions.editTags.showEditTagsModalForTrace(trace);
    }
  };
  const comparisonModal = showCompare && (
    <GenAITraceComparisonModal traceIds={selectedTraceIds} onClose={() => setShowCompare(false)} />
  );

  if (onClearSelection) {
    return (
      <>
        <div
          css={{
            position: 'absolute',
            insetInline: theme.spacing.md,
            bottom: theme.spacing.md,
            display: 'flex',
            justifyContent: 'center',
            zIndex: theme.options.zIndexBase + 2,
            pointerEvents: 'none',
          }}
        >
          <Toolbar.Root
            ref={floatingBar}
            aria-label={intl.formatMessage({
              defaultMessage: 'Bulk actions',
              description: 'Accessible label for the selected traces floating toolbar',
            })}
            css={{
              pointerEvents: 'auto',
              minWidth: 0,
              maxWidth: '100%',
              borderColor: theme.colors.border,
              boxShadow: theme.shadows.md,
            }}
            onKeyDown={(event) => {
              // Escape from a portaled picker should close the picker and keep the selection.
              if (
                event.key === 'Escape' &&
                event.target instanceof Node &&
                event.currentTarget.contains(event.target)
              ) {
                onClearSelection();
              }
            }}
          >
            <span
              role="status"
              css={{
                flexShrink: 0,
                paddingInline: theme.spacing.sm,
                fontWeight: theme.typography.typographyBoldFontWeight,
              }}
            >
              <FormattedMessage
                defaultMessage="{count} selected"
                description="Number of traces selected for bulk actions"
                values={{ count: selectionCount }}
              />
            </span>
            <Toolbar.Button asChild>
              <Button
                componentId="mlflow.traces-v4.actions.clear"
                type="tertiary"
                icon={<CloseIcon />}
                aria-label={intl.formatMessage({
                  defaultMessage: 'Clear selection',
                  description: 'Accessible label for the button that deselects all traces',
                })}
                onClick={onClearSelection}
              />
            </Toolbar.Button>
            <Toolbar.Separator />
            <div
              css={{
                display: 'flex',
                alignItems: 'center',
                minWidth: 0,
                gap: theme.spacing.xs,
                flexWrap: 'wrap',
                padding: theme.spacing.xs,
                '& > *': { maxWidth: '100%' },
              }}
            >
              {actions.runJudges && (
                <Toolbar.Button asChild>
                  <Button
                    componentId="mlflow.traces-v4.actions.run-judges"
                    onClick={() => actions.runJudges?.showRunJudgesModal(selectedTraceIds)}
                  >
                    <FormattedMessage
                      defaultMessage="Run scorers"
                      description="Bulk action that runs scorers on the selected traces"
                    />
                  </Button>
                </Toolbar.Button>
              )}
              <Toolbar.Button asChild>
                <Button
                  componentId="mlflow.traces-v4.actions.add-to-dataset"
                  onClick={() => showAddToEvaluationDatasetModal?.(selectedEntries)}
                >
                  <FormattedMessage
                    defaultMessage="Add to evaluation datasets"
                    description="Bulk action that adds the selected traces to evaluation datasets"
                  />
                </Button>
              </Toolbar.Button>
              <AddToReviewQueueDropdown experimentId={experimentId} selectedTraceInfos={selectedTraceInfos}>
                <Toolbar.Button asChild>
                  <Button componentId="mlflow.traces-v4.actions.flag-for-review">
                    <FormattedMessage
                      defaultMessage="Flag for review"
                      description="Bulk action that assigns the selected traces to a review queue"
                    />
                  </Button>
                </Toolbar.Button>
              </AddToReviewQueueDropdown>
              <Toolbar.Separator />
              {(!isComparisonV2Enabled || canCompareInDrawer) && (
                <Toolbar.Button asChild>
                  <Button
                    componentId="mlflow.traces-v4.actions.compare"
                    disabled={!isComparisonV2Enabled && !canCompare}
                    onClick={openCompare}
                  >
                    {isComparisonV2Enabled ? (
                      <FormattedMessage
                        defaultMessage="Compare traces"
                        description="Bulk action that compares exactly two selected traces in the trace drawer"
                      />
                    ) : (
                      <FormattedMessage
                        defaultMessage="Compare"
                        description="Bulk action that opens a side-by-side comparison of the selected traces"
                      />
                    )}
                  </Button>
                </Toolbar.Button>
              )}
              <Toolbar.Button asChild>
                <Button componentId="mlflow.traces-v4.actions.edit-tags" disabled={!canEditTags} onClick={editTags}>
                  <FormattedMessage
                    defaultMessage="Edit tags"
                    description="Bulk action that edits the tags on the single selected trace"
                  />
                </Button>
              </Toolbar.Button>
              <Toolbar.Button asChild>
                <Button componentId="mlflow.traces-v4.actions.delete" icon={<TrashIcon />} onClick={onDelete}>
                  <FormattedMessage
                    defaultMessage="Delete"
                    description="Bulk action that deletes the selected traces"
                  />
                </Button>
              </Toolbar.Button>
            </div>
          </Toolbar.Root>
        </div>
        {comparisonModal}
      </>
    );
  }

  const trigger = (
    <Button
      componentId="mlflow.traces-v4.actions.trigger"
      // The button only renders while traces are selected, so it's always primary-styled here to
      // signal that bulk actions are available for the current selection.
      type="primary"
      icon={<OverflowIcon />}
      endIcon={<ChevronDownIcon />}
      // Names the button when its label collapses to icon-only.
      aria-label={intl.formatMessage({
        defaultMessage: 'Actions for selected traces',
        description: 'Aria label for the bulk actions dropdown trigger in the V4 traces toolbar',
      })}
    >
      <ToolbarCollapsibleLabel>
        <FormattedMessage
          defaultMessage="Actions ({count})"
          description="Label for the bulk actions dropdown trigger, showing how many traces are selected"
          values={{ count: selectionCount }}
        />
      </ToolbarCollapsibleLabel>
    </Button>
  );

  return showReviewQueue ? (
    // While flagging, the review-queue picker takes over the same trigger button as its popover
    // anchor; closing it returns to the menu. Only one trigger is ever in the DOM at a time.
    <AddToReviewQueueDropdown
      experimentId={experimentId}
      selectedTraceInfos={selectedTraceInfos}
      open={showReviewQueue}
      popoverAlign="end"
      onOpenChange={(open) => {
        if (!open) {
          setShowReviewQueue(false);
        }
      }}
    >
      {trigger}
    </AddToReviewQueueDropdown>
  ) : (
    <>
      <DropdownMenu.Root>
        <DropdownMenu.Trigger asChild>{trigger}</DropdownMenu.Trigger>
        <DropdownMenu.Content align="end">
          {!isComparisonV2Enabled && (
            <>
              <DropdownMenu.Item
                componentId="mlflow.traces-v4.actions.compare"
                onClick={openCompare}
                disabled={!canCompare}
              >
                <FormattedMessage
                  defaultMessage="Compare"
                  description="Bulk action that opens a side-by-side comparison of the selected traces"
                />
              </DropdownMenu.Item>
              <DropdownMenu.Separator />
            </>
          )}
          <DropdownMenu.Group>
            <DropdownMenu.Label css={groupLabelStyles}>
              <FormattedMessage
                defaultMessage="Use for evaluation"
                description="Group label for the evaluation-related bulk actions in the V4 traces toolbar"
              />
            </DropdownMenu.Label>
            {actions.runJudges && (
              <DropdownMenu.Item
                componentId="mlflow.traces-v4.actions.run-judges"
                css={groupItemStyles}
                onClick={() => actions.runJudges?.showRunJudgesModal(selectedTraceIds)}
              >
                <FormattedMessage
                  defaultMessage="Run scorers"
                  description="Bulk action that runs scorers on the selected traces"
                />
              </DropdownMenu.Item>
            )}
            <DropdownMenu.Item
              componentId="mlflow.traces-v4.actions.add-to-dataset"
              css={groupItemStyles}
              onClick={() => showAddToEvaluationDatasetModal?.(selectedEntries)}
            >
              <FormattedMessage
                defaultMessage="Add to evaluation datasets"
                description="Bulk action that adds the selected traces to evaluation datasets"
              />
            </DropdownMenu.Item>
            <DropdownMenu.Item
              componentId="mlflow.traces-v4.actions.flag-for-review"
              css={groupItemStyles}
              onClick={() => setShowReviewQueue(true)}
            >
              <FormattedMessage
                defaultMessage="Flag for review"
                description="Bulk action that assigns the selected traces to a review queue"
              />
            </DropdownMenu.Item>
          </DropdownMenu.Group>
          <DropdownMenu.Separator />
          <DropdownMenu.Group>
            <DropdownMenu.Label css={groupLabelStyles}>
              <FormattedMessage
                defaultMessage="Edit"
                description="Group label for the trace-editing bulk actions in the V4 traces toolbar"
              />
            </DropdownMenu.Label>
            <DropdownMenu.Item
              componentId="mlflow.traces-v4.actions.edit-tags"
              css={groupItemStyles}
              disabled={!canEditTags}
              onClick={editTags}
            >
              <FormattedMessage
                defaultMessage="Edit tags"
                description="Bulk action that edits the tags on the single selected trace"
              />
            </DropdownMenu.Item>
            <DropdownMenu.Item componentId="mlflow.traces-v4.actions.delete" css={groupItemStyles} onClick={onDelete}>
              <DropdownMenu.IconWrapper>
                <TrashIcon />
              </DropdownMenu.IconWrapper>
              <FormattedMessage defaultMessage="Delete" description="Bulk action that deletes the selected traces" />
            </DropdownMenu.Item>
          </DropdownMenu.Group>
          {isComparisonV2Enabled && canCompareInDrawer && (
            <>
              <DropdownMenu.Separator />
              <DropdownMenu.Group>
                <DropdownMenu.Label css={groupLabelStyles}>
                  <FormattedMessage
                    defaultMessage="Debug"
                    description="Group label for trace debugging bulk actions in the V4 traces toolbar"
                  />
                </DropdownMenu.Label>
                <DropdownMenu.Item
                  componentId="mlflow.traces-v4.actions.compare"
                  css={groupItemStyles}
                  onClick={openCompare}
                >
                  <FormattedMessage
                    defaultMessage="Compare traces"
                    description="Bulk action that compares exactly two selected traces in the trace drawer"
                  />
                </DropdownMenu.Item>
              </DropdownMenu.Group>
            </>
          )}
        </DropdownMenu.Content>
      </DropdownMenu.Root>
      {comparisonModal}
    </>
  );
};
