import { Button, ChevronDownIcon, DropdownMenu, PlusIcon } from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';

interface AddDatasetRecordButtonProps {
  onAddManually: () => void;
  onAddFromTraces: () => void;
  isMultiturn: boolean;
}

export const AddDatasetRecordButton = ({
  onAddManually,
  onAddFromTraces,
  isMultiturn,
}: AddDatasetRecordButtonProps) => (
  <DropdownMenu.Root>
    <DropdownMenu.Trigger asChild>
      <Button componentId="mlflow.eval-datasets-v2.records.add-record" type="primary" icon={<PlusIcon />}>
        <FormattedMessage defaultMessage="Add record" description="Menu for adding records to an evaluation dataset" />
        <ChevronDownIcon aria-hidden />
      </Button>
    </DropdownMenu.Trigger>
    <DropdownMenu.Content align="end">
      <DropdownMenu.Item componentId="mlflow.eval-datasets-v2.records.add-manually" onSelect={onAddManually}>
        <FormattedMessage
          defaultMessage="Manually"
          description="Menu item that opens the manual dataset record editor"
        />
      </DropdownMenu.Item>
      <DropdownMenu.Item
        componentId="mlflow.eval-datasets-v2.records.add-from-traces"
        onSelect={onAddFromTraces}
        disabled={isMultiturn}
      >
        {isMultiturn ? (
          <FormattedMessage
            defaultMessage="From traces (single-turn datasets only)"
            description="Disabled trace import action for a multi-turn evaluation dataset"
          />
        ) : (
          <FormattedMessage
            defaultMessage="From traces"
            description="Menu item that opens the trace picker to add records to an evaluation dataset"
          />
        )}
      </DropdownMenu.Item>
    </DropdownMenu.Content>
  </DropdownMenu.Root>
);
