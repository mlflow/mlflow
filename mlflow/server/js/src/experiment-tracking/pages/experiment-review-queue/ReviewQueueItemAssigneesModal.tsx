import { useState } from 'react';

import { Alert, Modal, useDesignSystemTheme } from '@databricks/design-system';
import { useIntl } from 'react-intl';

import { useSetReviewQueueItemAssigneesMutation } from './hooks/useSetReviewQueueItemAssigneesMutation';
import { ReviewerChecklistCombobox } from './ReviewerChecklistCombobox';
import type { ReviewQueueItem } from './types';

type AssignmentTarget = { item: ReviewQueueItem } | { queueId: string; itemIds: string[]; operation: 'add' | 'remove' };

export const ReviewQueueItemAssigneesModal = ({
  target,
  reviewers,
  onClose,
}: {
  target: AssignmentTarget;
  reviewers: string[];
  onClose: () => void;
}) => {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  const [assignees, setAssignees] = useState(() => new Set('item' in target ? target.item.assignees : []));
  const bulk = 'itemIds' in target;
  const title = bulk
    ? intl.formatMessage(
        {
          defaultMessage: '{operation, select, add {Add assignees} remove {Remove assignees} other {Edit assignees}}',
          description: 'Title of the modal to update assignees on selected review queue items',
        },
        { operation: target.operation },
      )
    : intl.formatMessage({
        defaultMessage: 'Edit assignees',
        description: 'Title of the modal for assigning reviewers to a review queue item',
      });
  const { mutate, isLoading, error } = useSetReviewQueueItemAssigneesMutation();

  return (
    <Modal
      componentId="mlflow.experiment-review-queue.item-assignees.modal"
      visible
      zIndex={theme.options.zIndexBase + 10}
      title={title}
      okText={intl.formatMessage({
        defaultMessage: 'Save',
        description: 'Save review queue item assignees',
      })}
      confirmLoading={isLoading}
      onCancel={onClose}
      okButtonProps={{ disabled: bulk && (assignees.size === 0 || target.itemIds.length === 0) }}
      onOk={() => {
        const params = bulk
          ? { queue_id: target.queueId, item_ids: target.itemIds, operation: target.operation }
          : { queue_id: target.item.queue_id, item_id: target.item.item_id };
        mutate({ ...params, assignees: [...assignees] }, { onSuccess: onClose });
      }}
    >
      <div css={{ display: 'flex', flexDirection: 'column', gap: 'var(--db-space-2)' }}>
        <ReviewerChecklistCombobox
          componentId="mlflow.experiment-review-queue.item-assignees.reviewers"
          usernames={reviewers}
          checkedUsers={assignees}
          onToggle={(username) =>
            setAssignees((prev) => {
              const next = new Set(prev);
              if (next.has(username)) {
                next.delete(username);
              } else {
                next.add(username);
              }
              return next;
            })
          }
          triggerValue={[...assignees]}
          dropdownZIndex={theme.options.zIndexBase + 100}
          disabled={isLoading}
          maxSelected={bulk && target.operation === 'remove' ? undefined : 5}
        />
        {error && (
          <Alert
            componentId="mlflow.experiment-review-queue.item-assignees.error"
            type="error"
            closable={false}
            description={error.message}
            message={intl.formatMessage({
              defaultMessage: 'Could not save assignees. Try again.',
              description: 'Error saving review queue item assignees',
            })}
          />
        )}
      </div>
    </Modal>
  );
};
