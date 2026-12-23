import { useEffect, useRef, useState } from 'react';
import { Alert, Button, DropdownMenu, FormUI, Input, Modal, OverflowIcon } from '@databricks/design-system';
import type { InputRef, TextAreaRef } from '@databricks/design-system';
import { defineMessages, FormattedMessage, useIntl } from 'react-intl';

import { ErrorWrapper } from '../../common/utils/ErrorWrapper';
import { MlflowService } from '../sdk/MlflowService';
import type { ExperimentEntity } from '../types';
import { NOTE_CONTENT_TAG } from '../utils/NoteUtils';
import {
  canDeleteExperiment,
  canModifyExperiment,
  canRenameExperiment,
} from './experiment-page/utils/experimentPage.common-utils';

export type ExperimentRowAction = 'description' | 'rename' | 'delete';

const actionLabels = defineMessages({
  description: {
    defaultMessage: 'Edit description',
    description: 'Action to edit an experiment description from the experiment list',
  },
  rename: {
    defaultMessage: 'Rename',
    description: 'Action to rename an experiment from the experiment list',
  },
  delete: {
    defaultMessage: 'Delete',
    description: 'Action to delete an experiment from the experiment list',
  },
});

export const ExperimentListRowActions = ({
  experiment,
  onAction,
}: {
  experiment: ExperimentEntity;
  onAction: (action: ExperimentRowAction, trigger: HTMLButtonElement | null) => void;
}) => {
  const intl = useIntl();
  const triggerRef = useRef<HTMLButtonElement>(null);
  const canEditDescription = canModifyExperiment(experiment);
  const canRename = canRenameExperiment(experiment);
  const canDelete = canDeleteExperiment(experiment);
  if (!canEditDescription && !canRename && !canDelete) return null;

  return (
    <DropdownMenu.Root modal={false}>
      <DropdownMenu.Trigger asChild>
        <Button
          ref={triggerRef}
          componentId="mlflow.experiment_list_view.row_actions"
          size="small"
          type="tertiary"
          icon={<OverflowIcon />}
          aria-label={intl.formatMessage(
            {
              defaultMessage: 'Actions for {name}',
              description: 'Accessible label for the actions menu of an experiment',
            },
            { name: experiment.name },
          )}
        />
      </DropdownMenu.Trigger>
      <DropdownMenu.Content align="end">
        {canEditDescription && (
          <DropdownMenu.Item
            componentId="mlflow.experiment_list_view.row_actions.description"
            onSelect={() => onAction('description', triggerRef.current)}
          >
            <FormattedMessage {...actionLabels.description} />
          </DropdownMenu.Item>
        )}
        {canRename && (
          <DropdownMenu.Item
            componentId="mlflow.experiment_list_view.row_actions.rename"
            onSelect={() => onAction('rename', triggerRef.current)}
          >
            <FormattedMessage {...actionLabels.rename} />
          </DropdownMenu.Item>
        )}
        {canDelete && (
          <DropdownMenu.Item
            componentId="mlflow.experiment_list_view.row_actions.delete"
            onSelect={() => onAction('delete', triggerRef.current)}
          >
            <FormattedMessage {...actionLabels.delete} />
          </DropdownMenu.Item>
        )}
      </DropdownMenu.Content>
    </DropdownMenu.Root>
  );
};

export const ExperimentListEditDialog = ({
  experiment,
  action,
  onClose,
  onSaved,
}: {
  experiment: ExperimentEntity;
  action: Exclude<ExperimentRowAction, 'delete'>;
  onClose: () => void;
  onSaved: () => void | Promise<void>;
}) => {
  const intl = useIntl();
  const isRename = action === 'rename';
  const originalValue = isRename
    ? experiment.name
    : (experiment.tags?.find(({ key }) => key === NOTE_CONTENT_TAG)?.value ?? '');
  const nameRef = useRef<InputRef>(null);
  const descriptionRef = useRef<TextAreaRef>(null);
  const [visible, setVisible] = useState(true);
  const [value, setValue] = useState(originalValue);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string>();
  const updatedValue = isRename ? value.trim() : value;
  const canSave = updatedValue !== originalValue && (!isRename || Boolean(updatedValue));

  useEffect(() => {
    (nameRef.current ?? descriptionRef.current)?.focus();
  }, []);

  const save = async () => {
    if (saving || !canSave) return;
    setSaving(true);
    setError(undefined);
    try {
      if (isRename) {
        await MlflowService.updateExperiment({ experiment_id: experiment.experimentId, new_name: updatedValue });
      } else {
        await MlflowService.setExperimentTag({
          experiment_id: experiment.experimentId,
          key: NOTE_CONTENT_TAG,
          value: updatedValue,
        });
      }
      await onSaved();
      setVisible(false);
    } catch (error) {
      const message =
        error instanceof ErrorWrapper ? error.getMessageField() : error instanceof Error ? error.message : undefined;
      setError(
        message ??
          intl.formatMessage({
            defaultMessage: 'Failed to update the experiment.',
            description: 'Fallback error shown when saving an experiment list edit fails',
          }),
      );
    } finally {
      setSaving(false);
    }
  };

  const changeValue = (event: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => {
    setValue(event.target.value);
    setError(undefined);
  };

  return (
    <Modal
      componentId="mlflow.experiment_list_view.edit_experiment"
      visible={visible}
      afterClose={onClose}
      title={
        isRename ? (
          <FormattedMessage defaultMessage="Rename experiment" description="Title of the experiment rename dialog" />
        ) : (
          <FormattedMessage {...actionLabels.description} />
        )
      }
      okText={<FormattedMessage defaultMessage="Save" description="Save an experiment name or description" />}
      okButtonProps={{ disabled: !canSave, loading: saving }}
      onOk={save}
      onCancel={() => {
        if (!saving) setVisible(false);
      }}
    >
      {error && (
        <Alert
          componentId="mlflow.experiment_list_view.edit_experiment_error"
          message={error}
          type="error"
          closable={false}
        />
      )}
      <FormUI.Label htmlFor="experiment-list-edit-value">
        {isRename ? (
          <FormattedMessage defaultMessage="Experiment name" description="Label for the experiment rename field" />
        ) : (
          <FormattedMessage defaultMessage="Description" description="Label for the experiment description field" />
        )}
      </FormUI.Label>
      {isRename ? (
        <Input
          id="experiment-list-edit-value"
          componentId="mlflow.experiment_list_view.edit_name"
          ref={nameRef}
          value={value}
          onChange={changeValue}
          disabled={saving}
        />
      ) : (
        <Input.TextArea
          id="experiment-list-edit-value"
          componentId="mlflow.experiment_list_view.edit_description"
          ref={descriptionRef}
          value={value}
          onChange={changeValue}
          disabled={saving}
          rows={5}
        />
      )}
    </Modal>
  );
};
