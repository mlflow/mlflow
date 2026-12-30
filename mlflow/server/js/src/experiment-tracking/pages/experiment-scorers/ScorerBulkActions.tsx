import { useState } from 'react';
import { Button, Checkbox, DangerModal, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';
import { isExpectationsTemplate, type ScheduledScorer } from './types';
import { isAutoEvaluationSupported } from './utils/scorerUtils';
import { hasTemplateVariable } from './utils/templateUtils';

export type ScorerBulkAction = 'start' | 'stop' | 'delete';

export function getBulkScorers(scorers: ScheduledScorer[], action: ScorerBulkAction): ScheduledScorer[] {
  if (action === 'delete') return scorers;
  if (action === 'stop') return scorers.filter((scorer) => (scorer.sampleRate ?? 0) > 0);
  return scorers.filter((scorer) => {
    if (scorer.type !== 'llm' || !scorer.model || scorer.disableMonitoring || (scorer.sampleRate ?? 0) > 0) {
      return false;
    }
    const needsExpectations =
      isExpectationsTemplate(scorer.llmTemplate) || hasTemplateVariable(scorer.instructions, 'expectations');
    return isAutoEvaluationSupported(scorer.model, needsExpectations);
  });
}

interface ScorerBulkActionsProps {
  allSelected: boolean;
  selected: ScheduledScorer[];
  onSelectAll: (checked: boolean) => void;
  isPending: boolean;
  monitoringUnavailable?: boolean;
  onAction: (action: ScorerBulkAction) => Promise<void>;
}

export function ScorerBulkActions({
  allSelected,
  selected,
  onSelectAll,
  isPending,
  monitoringUnavailable,
  onAction,
}: ScorerBulkActionsProps) {
  const { theme } = useDesignSystemTheme();
  const [showDelete, setShowDelete] = useState(false);
  const count = selected.length;
  return (
    <div css={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: theme.spacing.sm }}>
      <Checkbox
        componentId="mlflow.experiment-scorers.bulk.select-all"
        isChecked={count > 0 && !allSelected ? null : allSelected}
        isDisabled={isPending}
        onChange={onSelectAll}
      >
        <FormattedMessage defaultMessage="Select all judges" description="Checkbox for selecting all visible judges" />
      </Checkbox>
      {count > 0 && (
        <>
          <span role="status">
            <FormattedMessage
              defaultMessage="{count, plural, one {# judge selected} other {# judges selected}}"
              description="Selected judge count in the bulk actions toolbar"
              values={{ count }}
            />
          </span>
          <Button
            componentId="mlflow.experiment-scorers.bulk.start"
            disabled={isPending || monitoringUnavailable || !getBulkScorers(selected, 'start').length}
            onClick={() => onAction('start')}
          >
            <FormattedMessage
              defaultMessage="Start monitoring (100%)"
              description="Bulk action starting automatic evaluation for eligible judges at full sampling"
            />
          </Button>
          <Button
            componentId="mlflow.experiment-scorers.bulk.stop"
            disabled={isPending || monitoringUnavailable || !getBulkScorers(selected, 'stop').length}
            onClick={() => onAction('stop')}
          >
            <FormattedMessage
              defaultMessage="Stop monitoring"
              description="Bulk action stopping automatic evaluation"
            />
          </Button>
          <Button
            componentId="mlflow.experiment-scorers.bulk.delete"
            danger
            disabled={isPending}
            onClick={() => setShowDelete(true)}
          >
            <FormattedMessage defaultMessage="Delete" description="Bulk action to delete selected judges" />
          </Button>
          <Button
            componentId="mlflow.experiment-scorers.bulk.clear"
            type="tertiary"
            disabled={isPending}
            onClick={() => onSelectAll(false)}
          >
            <FormattedMessage defaultMessage="Clear selection" description="Button clearing the selected judges" />
          </Button>
        </>
      )}
      <DangerModal
        componentId="mlflow.experiment-scorers.bulk.confirm-delete"
        title={
          <FormattedMessage
            defaultMessage="Delete judges"
            description="Title of the bulk judge deletion confirmation"
          />
        }
        okText={<FormattedMessage defaultMessage="Delete" description="Confirm deletion of selected judges" />}
        visible={showDelete}
        confirmLoading={isPending}
        onCancel={() => {
          if (!isPending) setShowDelete(false);
        }}
        onOk={async () => {
          await onAction('delete');
          setShowDelete(false);
        }}
      >
        <FormattedMessage
          defaultMessage="Delete {count, plural, one {# selected judge} other {# selected judges}}? This action cannot be undone."
          description="Confirmation before deleting selected judges"
          values={{ count }}
        />
      </DangerModal>
    </div>
  );
}
