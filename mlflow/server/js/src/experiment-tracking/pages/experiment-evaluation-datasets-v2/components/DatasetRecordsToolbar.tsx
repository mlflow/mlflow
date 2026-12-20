import { type RefObject } from 'react';
import { Button, Input, type InputRef, PlusIcon, SearchIcon, useDesignSystemTheme } from '@databricks/design-system';
import { useIntl } from 'react-intl';

export interface DatasetRecordsToolbarProps {
  /** Local search input value. Owned by the controller's `useDebouncedSearchInput`. */
  searchInputValue: string;
  onSearchInputChange: (next: string) => void;
  onSearchClear: () => void;
  onRefresh: () => void;
  isRefreshing: boolean;
  /** Timestamp (ms) of the last successful records fetch — drives the refresh tooltip. */
  lastRefreshTime: number | undefined;
  onAddRecord: () => void;
  /** Slot for additional toolbar controls (column selector, etc.). */
  trailingControls?: React.ReactNode;
  /** Additional action rendered before Add record. */
  beforeAddRecordControl?: React.ReactNode;
  /** Forwarded to the search Input so callers can focus it (e.g. via the "/" hotkey). */
  searchInputRef?: RefObject<InputRef>;
}

export const DatasetRecordsToolbar = ({
  searchInputValue,
  onSearchInputChange,
  onSearchClear,
  onRefresh,
  isRefreshing,
  lastRefreshTime,
  onAddRecord,
  trailingControls,
  beforeAddRecordControl,
  searchInputRef,
}: DatasetRecordsToolbarProps) => {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();

  return (
    <div
      css={{
        display: 'flex',
        alignItems: 'center',
        gap: theme.spacing.sm,
      }}
    >
      <Input
        ref={searchInputRef}
        componentId="mlflow.eval-datasets-v2.records.search"
        prefix={<SearchIcon />}
        allowClear
        value={searchInputValue}
        placeholder={intl.formatMessage({
          defaultMessage: 'Search inputs, expectations…',
          description: 'Placeholder for the search input on the V2 dataset records page',
        })}
        aria-label={intl.formatMessage({
          defaultMessage: 'Search records by inputs or expectations',
          description:
            'Aria label for the search input on the V2 dataset records page (placeholder is not a label per WCAG 1.3.1)',
        })}
        onChange={(e) => onSearchInputChange(e.target.value)}
        onClear={onSearchClear}
        css={{ maxWidth: 360 }}
      />
      {trailingControls}
      <div css={{ flex: 1 }} />
      {beforeAddRecordControl}
      <Button
        componentId="mlflow.eval-datasets-v2.records.add-record"
        type="primary"
        icon={<PlusIcon />}
        onClick={onAddRecord}
      >
        {intl.formatMessage({
          defaultMessage: 'Add record',
          description: 'Primary button text for adding a new dataset record on the V2 dataset records page',
        })}
      </Button>
    </div>
  );
};
