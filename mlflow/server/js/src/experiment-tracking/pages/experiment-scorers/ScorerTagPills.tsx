import { useState } from 'react';
import { uniqueId } from 'lodash';
import { Alert, Button, Input, Modal, PlusIcon, Tag, Typography } from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';

import { scorerTagLabel } from './utils/scorerFilters';

export type UpdateScorerTags = (tags: Record<string, string>, deleteKeys: string[]) => Promise<void>;

type Draft = { originalKey?: string; key: string; value: string };

export function ScorerTagPills({
  tags = {},
  onUpdate,
}: {
  tags?: Record<string, string>;
  onUpdate?: UpdateScorerTags;
}) {
  const intl = useIntl();
  const [inputId] = useState(() => uniqueId('judge-tag-'));
  const [draft, setDraft] = useState<Draft>();
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string>();
  const entries = Object.entries(tags);
  const originalKey = draft?.originalKey;
  const draftKey = draft?.key.trim() ?? '';
  const duplicateKey = draftKey !== '' && entries.some(([key]) => key !== originalKey && key.trim() === draftKey);

  const apply = async (changes: Record<string, string>, deleteKeys: string[]) => {
    if (!onUpdate || saving) {
      return;
    }
    setSaving(true);
    setError(undefined);
    try {
      await onUpdate(changes, deleteKeys);
      setDraft(undefined);
    } catch (err) {
      setError(
        err instanceof Error && err.message
          ? err.message
          : intl.formatMessage({
              defaultMessage: 'Could not save judge tags.',
              description: 'Fallback error for a failed judge tag update',
            }),
      );
    } finally {
      setSaving(false);
    }
  };

  const open = (tag: Draft) => {
    setError(undefined);
    setDraft(tag);
  };

  if (!onUpdate && entries.length === 0) {
    return null;
  }

  return (
    <div
      css={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 'var(--db-space-1)', minWidth: 0 }}
      onClick={(event) => {
        if (onUpdate) {
          event.stopPropagation();
        }
      }}
    >
      {entries.map(([key, value]) => {
        const label = scorerTagLabel(key, value);
        const pill = (
          <Tag key={key} componentId="mlflow.experiment-scorers.tag" css={{ maxWidth: '100%' }}>
            <Typography.Text title={label} ellipsis css={{ maxWidth: 240 }}>
              {label}
            </Typography.Text>
          </Tag>
        );
        return onUpdate ? (
          <button
            key={key}
            type="button"
            onClick={() => open({ originalKey: key, key, value })}
            aria-label={intl.formatMessage(
              { defaultMessage: 'Edit tag {tag}', description: 'Accessible name of an editable judge tag pill' },
              { tag: label },
            )}
            css={{ background: 'none', border: 0, padding: 0, cursor: 'pointer', maxWidth: '100%' }}
          >
            {pill}
          </button>
        ) : (
          pill
        );
      })}
      {onUpdate && (
        <Button
          componentId="mlflow.experiment-scorers.add-tag"
          type="tertiary"
          size="small"
          icon={<PlusIcon />}
          onClick={() => open({ key: '', value: '' })}
        >
          <FormattedMessage defaultMessage="Add tag" description="Button that opens the add judge tag dialog" />
        </Button>
      )}
      {draft && (
        <Modal
          componentId="mlflow.experiment-scorers.edit-tag"
          visible
          title={
            originalKey === undefined ? (
              <FormattedMessage defaultMessage="Add judge tag" description="Title for the add judge tag dialog" />
            ) : (
              <FormattedMessage defaultMessage="Edit judge tag" description="Title for the edit judge tag dialog" />
            )
          }
          onCancel={() => {
            if (!saving) {
              setDraft(undefined);
            }
          }}
          confirmLoading={saving}
          cancelButtonProps={{ disabled: saving }}
          okButtonProps={{ disabled: !draftKey || duplicateKey }}
          okText={<FormattedMessage defaultMessage="Save" description="Save button for the judge tag dialog" />}
          onOk={() =>
            apply(
              { [draftKey]: draft.value },
              originalKey !== undefined && originalKey !== draftKey ? [originalKey] : [],
            )
          }
        >
          <div css={{ display: 'grid', gap: 'var(--db-space-2)' }}>
            <label htmlFor={inputId + '-key'}>
              <FormattedMessage defaultMessage="Tag key" description="Key input for a judge tag" />
            </label>
            <Input
              componentId="mlflow.experiment-scorers.tag-key"
              id={inputId + '-key'}
              value={draft.key}
              disabled={saving}
              onChange={(event) => setDraft({ ...draft, key: event.target.value })}
            />
            {duplicateKey && (
              <Alert
                componentId="mlflow.experiment-scorers.duplicate-tag"
                type="error"
                message={
                  <FormattedMessage
                    defaultMessage="A tag with this key already exists."
                    description="Duplicate judge tag key error"
                  />
                }
                closable={false}
              />
            )}
            <label htmlFor={inputId + '-value'}>
              <FormattedMessage defaultMessage="Tag value" description="Value input for a judge tag" />
            </label>
            <Input
              componentId="mlflow.experiment-scorers.tag-value"
              id={inputId + '-value'}
              value={draft.value}
              disabled={saving}
              onChange={(event) => setDraft({ ...draft, value: event.target.value })}
            />
            {originalKey !== undefined && (
              <Button
                componentId="mlflow.experiment-scorers.remove-tag"
                danger
                css={{ justifySelf: 'start' }}
                disabled={saving}
                onClick={() => apply({}, [originalKey])}
              >
                <FormattedMessage defaultMessage="Remove tag" description="Remove the current judge tag" />
              </Button>
            )}
            {error && (
              <Alert
                componentId="mlflow.experiment-scorers.tag-save-error"
                type="error"
                message={error}
                closable={false}
              />
            )}
          </div>
        </Modal>
      )}
    </div>
  );
}
