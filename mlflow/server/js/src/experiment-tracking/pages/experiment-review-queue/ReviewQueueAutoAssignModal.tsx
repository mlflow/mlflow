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
import { useMutation, useQueryClient } from '@databricks/web-shared/query-client';
import { FormattedMessage, useIntl } from 'react-intl';

import { fetchAPI, getAjaxUrl } from '../../../common/utils/FetchUtils';
import { REVIEW_QUEUES_API_BASE } from './hooks/constants';
import { LIST_REVIEW_QUEUE_ITEMS_QUERY_KEY } from './hooks/useListReviewQueueItemsQuery';
import { ReviewerChecklistCombobox } from './ReviewerChecklistCombobox';

type Assignment = { item_id: string; assignees: string[] };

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
  const [preview, setPreview] = useState<Assignment[]>();
  const { mutate, isLoading, error, reset } = useMutation<{ items: Assignment[] }, Error, boolean>({
    mutationFn: (validateOnly) =>
      fetchAPI(getAjaxUrl(`${REVIEW_QUEUES_API_BASE}/items/auto-assign`), {
        method: 'POST',
        body: {
          queue_id: queueId,
          ...(itemIds === undefined ? {} : { item_ids: itemIds }),
          strategy,
          assignees_per_item: perItem,
          candidates: [...candidates],
          validate_only: validateOnly,
        },
      }),
    onSuccess: async ({ items }, validateOnly) => {
      if (validateOnly) {
        setPreview(items);
      } else {
        await queryClient.invalidateQueries({ queryKey: [LIST_REVIEW_QUEUE_ITEMS_QUERY_KEY, queueId] });
        onClose();
      }
    },
  });

  const clearPreview = () => {
    setPreview(undefined);
    reset();
  };
  const counts = new Map<string, number>();
  for (const assignment of preview ?? []) {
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
      okButtonProps={{ disabled: !preview?.length || isLoading }}
      onCancel={onClose}
      onOk={() => mutate(false)}
    >
      <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm }}>
        <Typography.Text>
          {itemIds !== undefined ? (
            <FormattedMessage
              defaultMessage="Assign unassigned pending items in the selection."
              description="Review queue auto-assignment scope when opening from selected items"
            />
          ) : (
            <FormattedMessage
              defaultMessage="Assign all unassigned pending items in this queue."
              description="Review queue auto-assignment scope when opening from queue settings"
            />
          )}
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
            {Array.from({ length: Math.min(5, reviewers.length) }, (_, index) => {
              const count = String(index + 1);
              return (
                <SimpleSelectOption key={count} value={count}>
                  {count}
                </SimpleSelectOption>
              );
            })}
          </SimpleSelect>
        </div>
        <ReviewerChecklistCombobox
          componentId="mlflow.experiment-review-queue.auto-assign.reviewers"
          usernames={reviewers}
          checkedUsers={candidates}
          triggerValue={[...candidates]}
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
        <div>
          <Button
            componentId="mlflow.experiment-review-queue.auto-assign.preview"
            disabled={candidates.size < perItem || isLoading}
            onClick={() => mutate(true)}
          >
            <FormattedMessage
              defaultMessage="Preview assignments"
              description="Preview review queue auto-assignment without changing any items"
            />
          </Button>
        </div>
        {preview && (
          <div aria-live="polite">
            <Typography.Text>
              <FormattedMessage
                defaultMessage="{count, plural, =0 {No items to assign} one {# item to assign} other {# items to assign}}"
                description="Number of eligible items in the review queue auto-assignment preview"
                values={{ count: preview.length }}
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
        {error && (
          <Alert
            componentId="mlflow.experiment-review-queue.auto-assign.error"
            type="error"
            closable={false}
            message={error.message}
          />
        )}
      </div>
    </Modal>
  );
};
