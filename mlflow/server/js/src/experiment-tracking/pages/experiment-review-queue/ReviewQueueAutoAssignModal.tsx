import { useState } from 'react';

import {
  Alert,
  Button,
  Modal,
  SimpleSelect,
  SimpleSelectOption,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { NetworkRequestError } from '@databricks/web-shared/errors';
import { useMutation, useQueryClient } from '@databricks/web-shared/query-client';
import { FormattedMessage, useIntl } from 'react-intl';

import { fetchOrFail, getAjaxUrl } from '../../../common/utils/FetchUtils';
import { REVIEW_QUEUES_API_BASE } from './hooks/constants';
import { LIST_REVIEW_QUEUE_ITEMS_QUERY_KEY } from './hooks/useListReviewQueueItemsQuery';
import { LIST_REVIEW_QUEUES_QUERY_KEY } from './hooks/useListReviewQueuesQuery';
import { ReviewerChecklistCombobox } from './ReviewerChecklistCombobox';

type AssignmentPlan = { items: { item_id: string; assignees: string[] }[]; stale?: boolean };

export const ReviewQueueAutoAssignModal = ({
  queueId,
  reviewers,
  itemIds,
  onClose,
}: {
  queueId: string;
  reviewers: string[];
  itemIds?: string[];
  onClose: () => void;
}) => {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  const queryClient = useQueryClient();
  const strategyLabel = intl.formatMessage({
    defaultMessage: 'Strategy',
    description: 'Review queue auto-assignment strategy field',
  });
  const reviewersPerItemLabel = intl.formatMessage({
    defaultMessage: 'Reviewers per item',
    description: 'Review queue automatic assignee count per item',
  });
  const [strategy, setStrategy] = useState('round_robin');
  const [perItem, setPerItem] = useState(1);
  const [candidates, setCandidates] = useState(() => new Set(reviewers));
  const [preview, setPreview] = useState<AssignmentPlan>();
  const eligible = reviewers.filter((user) => candidates.has(user));
  const { mutate, isLoading, error, reset } = useMutation<AssignmentPlan, Error, boolean>({
    mutationFn: async (validateOnly) => {
      try {
        const response = await fetchOrFail(getAjaxUrl(`${REVIEW_QUEUES_API_BASE}/items/auto-assign`), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            queue_id: queueId,
            item_ids: itemIds,
            strategy,
            assignees_per_item: perItem,
            candidates: eligible,
            validate_only: validateOnly,
            expected_assignments: validateOnly ? undefined : preview?.items,
          }),
        });
        return response.json();
      } catch (error) {
        if (!(error instanceof NetworkRequestError)) throw error;
        const body = await error.response?.json().catch(() => undefined);
        if (error.status === 409 && Array.isArray(body?.items)) return { items: body.items, stale: true };
        throw new Error(body?.message ?? error.message);
      }
    },
    onSettled: async (plan, error, validateOnly) => {
      if (error || !validateOnly) {
        await queryClient.invalidateQueries({ queryKey: [LIST_REVIEW_QUEUE_ITEMS_QUERY_KEY, queueId] });
        if (error || plan?.stale) await queryClient.invalidateQueries({ queryKey: [LIST_REVIEW_QUEUES_QUERY_KEY] });
      }
      if (plan && !validateOnly && !plan.stale) onClose();
      else setPreview(plan);
    },
  });

  const clearPreview = () => {
    setPreview(undefined);
    reset();
  };
  const currentPreview = itemIds?.length === 0 ? [] : preview?.items;
  const canApply = Boolean(currentPreview?.length) && eligible.length >= perItem && !isLoading;
  const counts = new Map<string, number>();
  for (const assignment of currentPreview ?? []) {
    for (const assignee of assignment.assignees) {
      counts.set(assignee, (counts.get(assignee) ?? 0) + 1);
    }
  }

  return (
    <Modal
      componentId="mlflow.experiment-review-queue.auto-assign.modal"
      visible
      title={intl.formatMessage({
        defaultMessage: 'Auto-assign items',
        description: 'Review queue auto-assignment modal title',
      })}
      cancelText={intl.formatMessage({ defaultMessage: 'Cancel', description: 'Cancel review queue auto-assignment' })}
      okText={intl.formatMessage({
        defaultMessage: 'Assign items',
        description: 'Confirm review queue auto-assignment',
      })}
      okButtonProps={{ disabled: !canApply }}
      cancelButtonProps={{ disabled: isLoading }}
      onCancel={isLoading ? undefined : onClose}
      onOk={canApply ? () => mutate(false) : undefined}
    >
      <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm }}>
        <Typography.Text>
          <FormattedMessage
            defaultMessage="{scope, select, selected {Assign unassigned pending items in the selection.} other {Assign all unassigned pending items in this queue.}}"
            description="Review queue auto-assignment scope"
            values={{ scope: itemIds === undefined ? 'queue' : 'selected' }}
          />
        </Typography.Text>
        <div
          css={{
            display: 'grid',
            gridTemplateColumns: 'max-content max-content',
            alignItems: 'center',
            gap: theme.spacing.sm,
          }}
        >
          <Typography.Text>{strategyLabel}</Typography.Text>
          <SimpleSelect
            componentId="mlflow.experiment-review-queue.auto-assign.strategy"
            label={strategyLabel}
            value={strategy}
            disabled={isLoading}
            contentProps={{ style: { zIndex: theme.options.zIndexBase + 100 } }}
            onChange={(event) => {
              setStrategy(event.target.value);
              clearPreview();
            }}
          >
            <SimpleSelectOption value="round_robin">
              <FormattedMessage
                defaultMessage="Round robin"
                description="Distribute review items evenly across reviewers"
              />
            </SimpleSelectOption>
            <SimpleSelectOption value="least_assigned">
              <FormattedMessage
                defaultMessage="Least assigned"
                description="Assign review items to the reviewers with the fewest pending items"
              />
            </SimpleSelectOption>
          </SimpleSelect>
          <Typography.Text>{reviewersPerItemLabel}</Typography.Text>
          <SimpleSelect
            componentId="mlflow.experiment-review-queue.auto-assign.reviewers-per-item"
            label={reviewersPerItemLabel}
            value={String(perItem)}
            disabled={isLoading}
            contentProps={{ style: { zIndex: theme.options.zIndexBase + 100 } }}
            onChange={(event) => {
              setPerItem(Number(event.target.value));
              clearPreview();
            }}
          >
            {Array.from({ length: Math.min(5, reviewers.length) }, (_, index) => (
              <SimpleSelectOption key={index + 1} value={String(index + 1)}>
                {index + 1}
              </SimpleSelectOption>
            ))}
          </SimpleSelect>
        </div>
        <ReviewerChecklistCombobox
          componentId="mlflow.experiment-review-queue.auto-assign.reviewers"
          usernames={reviewers}
          checkedUsers={new Set(eligible)}
          triggerValue={eligible}
          disabled={isLoading}
          dropdownZIndex={theme.options.zIndexBase + 100}
          onToggle={(user) => {
            const next = new Set(candidates);
            if (next.has(user)) {
              next.delete(user);
            } else {
              next.add(user);
            }
            setCandidates(next);
            clearPreview();
          }}
        />
        <Button
          css={{ alignSelf: 'flex-start' }}
          componentId="mlflow.experiment-review-queue.auto-assign.preview"
          disabled={eligible.length < perItem || itemIds?.length === 0 || isLoading}
          onClick={() => mutate(true)}
        >
          <FormattedMessage
            defaultMessage="Preview assignments"
            description="Preview review queue auto-assignment without changing any items"
          />
        </Button>
        {currentPreview && (
          <div aria-live="polite">
            <Typography.Text>
              <FormattedMessage
                defaultMessage="{count, plural, =0 {No items to assign} one {# item to assign} other {# items to assign}}"
                description="Number of eligible items in the review queue auto-assignment preview"
                values={{ count: currentPreview.length }}
              />
            </Typography.Text>
            {counts.size > 0 && (
              <ul>
                {[...counts].map(([user, count]) => (
                  <li key={user}>
                    <FormattedMessage
                      defaultMessage="{user}: {count, plural, one {# item} other {# items}}"
                      description="Assignment count for a reviewer in the auto-assignment preview"
                      values={{ user, count }}
                    />
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
        {(error || preview?.stale) && (
          <Alert
            componentId="mlflow.experiment-review-queue.auto-assign.error"
            type={error ? 'error' : 'warning'}
            closable={false}
            message={
              error?.message ?? (
                <FormattedMessage
                  defaultMessage="The queue changed. Review the updated assignments before applying."
                  description="Review queue assignment preview became stale"
                />
              )
            }
          />
        )}
      </div>
    </Modal>
  );
};
