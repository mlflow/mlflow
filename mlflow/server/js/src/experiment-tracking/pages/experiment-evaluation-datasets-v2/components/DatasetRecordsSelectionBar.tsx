import { Button, TrashIcon, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';

interface DatasetRecordsSelectionBarProps {
  count: number;
  onDelete: () => void;
  onClear: () => void;
}

export const DatasetRecordsSelectionBar = ({ count, onDelete, onClear }: DatasetRecordsSelectionBarProps) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();

  return (
    <div
      role="region"
      aria-label={intl.formatMessage({
        defaultMessage: 'Selected records',
        description: 'Accessible name of the selection bar below the dataset records table',
      })}
      css={{
        display: 'flex',
        flexWrap: 'wrap',
        flexShrink: 0,
        alignSelf: 'center',
        alignItems: 'center',
        justifyContent: 'center',
        gap: theme.spacing.sm,
        padding: `${theme.spacing.sm}px ${theme.spacing.md}px`,
        marginBottom: 'var(--db-space-2)',
        backgroundColor: 'var(--db-surface-base)',
        border: '1px solid var(--db-border-base)',
        borderRadius: 'var(--db-shape-container-small)',
        boxShadow: theme.shadows.lg,
      }}
    >
      <Typography.Text bold aria-live="polite" aria-atomic="true">
        <FormattedMessage
          defaultMessage="{count, plural, one {# record selected} other {# records selected}}"
          description="Count of selected records in the dataset records selection bar"
          values={{ count }}
        />
      </Typography.Text>
      <Button
        componentId="mlflow.eval-datasets-v2.records.selection-toolbar.delete"
        icon={<TrashIcon />}
        danger
        onClick={onDelete}
      >
        <FormattedMessage defaultMessage="Delete" description="Delete action in the dataset records selection bar" />
      </Button>
      <Button componentId="mlflow.eval-datasets-v2.records.selection-toolbar.clear" type="tertiary" onClick={onClear}>
        <FormattedMessage
          defaultMessage="Clear selection"
          description="Clear selection action in the dataset records selection bar"
        />
      </Button>
    </div>
  );
};
