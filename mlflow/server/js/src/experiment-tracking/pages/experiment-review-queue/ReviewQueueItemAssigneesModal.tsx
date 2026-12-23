import { useState } from 'react';

import { Alert, Modal, useDesignSystemTheme } from '@databricks/design-system';
import { useIntl } from 'react-intl';

import { useSetReviewQueueItemAssigneesMutation } from './hooks/useSetReviewQueueItemAssigneesMutation';
import { ReviewerChecklistCombobox } from './ReviewerChecklistCombobox';
import type { ReviewQueueItem } from './types';

export const ReviewQueueItemAssigneesModal = ({
  item,
  reviewers,
  onClose,
}: {
  item: ReviewQueueItem;
  reviewers: string[];
  onClose: () => void;
}) => {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  const [assignees, setAssignees] = useState(() => new Set(item.assignees));
  const { mutate, isLoading, error } = useSetReviewQueueItemAssigneesMutation();

  return (
    <Modal
      componentId="mlflow.experiment-review-queue.item-assignees.modal"
      visible
      title={intl.formatMessage({
        defaultMessage: 'Edit assignees',
        description: 'Title of the modal for assigning reviewers to a review queue item',
      })}
      okText={intl.formatMessage({
        defaultMessage: 'Save',
        description: 'Save review queue item assignees',
      })}
      confirmLoading={isLoading}
      onCancel={onClose}
      onOk={() =>
        mutate({ queue_id: item.queue_id, item_id: item.item_id, assignees: [...assignees] }, { onSuccess: onClose })
      }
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
          maxSelected={5}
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
