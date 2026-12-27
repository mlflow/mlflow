import { Button, ChevronDownIcon, DropdownMenu, Modal, OverflowIcon } from '@databricks/design-system';
import { useIntl } from '@databricks/i18n';
import type { RowSelectionState } from '@tanstack/react-table';
import { useCallback, useMemo, useState } from 'react';
import { FormattedMessage } from 'react-intl';
import { useDeleteRuns } from '../../components/experiment-page/hooks/useDeleteRuns';
import { RenameRunModal } from '../../components/modals/RenameRunModal';
import type { RunEntity } from '../../types';
import { ErrorWrapper } from '@mlflow/mlflow/src/common/utils/ErrorWrapper';

export const ExperimentEvaluationRunsTableActions = ({
  rowSelection,
  setRowSelection,
  refetchRuns,
  runs = [],
  onCompare,
  selectedRunUuid,
  compareToRunUuid,
  enableImprovedComparison,
  enableNewCompare = false,
  foldCompareIntoMenu = false,
  setIsComparisonMode,
  onFilterChartToSelectedRuns,
  isChartFilteredToSelection = false,
  onDownloadSelectedRuns,
  isDownloadingSelectedRuns,
}: {
  rowSelection: RowSelectionState;
  setRowSelection: (selection: RowSelectionState) => void;
  refetchRuns: () => void;
  /** Table rows; needed to prefill the rename modal with the selected run's current name. */
  runs?: RunEntity[];
  onCompare?: (runUuid1: string, runUuid2: string) => void;
  selectedRunUuid?: string;
  compareToRunUuid?: string;
  enableImprovedComparison?: boolean;
  /** New-compare flag: the standalone Compare button owns navigation, so this menu hides Compare. */
  enableNewCompare?: boolean;
  /** V2 folds Compare into this menu and includes the selected-run count in the trigger label. */
  foldCompareIntoMenu?: boolean;
  setIsComparisonMode?: (isComparisonMode: boolean) => void;
  onFilterChartToSelectedRuns?: () => void;
  isChartFilteredToSelection?: boolean;
  onDownloadSelectedRuns?: () => void;
  isDownloadingSelectedRuns?: boolean;
}) => {
  const intl = useIntl();
  const [deleteModalVisible, setDeleteModalVisible] = useState(false);
  const [renameModalVisible, setRenameModalVisible] = useState(false);

  const selectedRunUuids = useMemo(
    () =>
      Object.entries(rowSelection)
        .filter(([_, value]) => value)
        .map(([key]) => key),
    [rowSelection],
  );

  const runToRename = useMemo(
    () => (selectedRunUuids.length === 1 ? runs.find((run) => run.info.runUuid === selectedRunUuids[0]) : undefined),
    [runs, selectedRunUuids],
  );

  const { mutate, isLoading } = useDeleteRuns({
    onSuccess: () => {
      refetchRuns();
      setRowSelection({});
      setDeleteModalVisible(false);
    },
  });

  const handleDelete = useCallback(() => {
    mutate({ runUuids: selectedRunUuids });
  }, [mutate, selectedRunUuids]);

  // Original Compare logic (used when flag is OFF)
  const handleCompare = useCallback(() => {
    if (selectedRunUuids.length === 2 && onCompare) {
      onCompare(selectedRunUuids[0], selectedRunUuids[1]);
      setIsComparisonMode?.(true);
    }
  }, [onCompare, selectedRunUuids, setIsComparisonMode]);

  const isCompareEnabled = selectedRunUuids.length === 2;

  // Disable compare if already comparing the same 2 runs
  const isAlreadyComparingSelectedRuns = useMemo(() => {
    if (!selectedRunUuid || !compareToRunUuid || selectedRunUuids.length !== 2) {
      return false;
    }
    const compareSet = new Set([selectedRunUuid, compareToRunUuid]);
    return selectedRunUuids.every((uuid) => compareSet.has(uuid));
  }, [selectedRunUuid, compareToRunUuid, selectedRunUuids]);

  const isCompareDisabled = !isCompareEnabled || isAlreadyComparingSelectedRuns;

  // The legacy toolbar with improved comparison renders its own Compare button; V2 always folds it in here.
  const showCompareItem = !enableNewCompare && (foldCompareIntoMenu || !enableImprovedComparison);

  const noRunsSelected = selectedRunUuids.length === 0;

  return (
    <>
      <DropdownMenu.Root>
        <DropdownMenu.Trigger asChild disabled={noRunsSelected}>
          {enableNewCompare ? (
            <Button
              componentId="mlflow.eval-runs.actions-button"
              disabled={noRunsSelected}
              icon={<OverflowIcon />}
              aria-label={intl.formatMessage({
                defaultMessage: 'Actions',
                description: 'Accessible label for the experiment evaluation runs actions menu button',
              })}
            />
          ) : (
            <Button
              type="primary"
              componentId="mlflow.eval-runs.actions-button"
              disabled={noRunsSelected}
              endIcon={<ChevronDownIcon />}
            >
              {foldCompareIntoMenu ? (
                <FormattedMessage
                  defaultMessage="Actions ({numRuns})"
                  description="Experiment evaluation runs table actions button, with the number of selected runs"
                  values={{ numRuns: selectedRunUuids.length }}
                />
              ) : (
                <FormattedMessage
                  defaultMessage="Actions"
                  description="Experiment evaluation runs table actions button"
                />
              )}
            </Button>
          )}
        </DropdownMenu.Trigger>
        <DropdownMenu.Content {...(enableNewCompare ? { align: 'end' as const } : {})}>
          {onFilterChartToSelectedRuns && (
            <DropdownMenu.CheckboxItem
              componentId="mlflow.eval-runs.actions.filter-chart-to-selected"
              checked={isChartFilteredToSelection}
              onSelect={onFilterChartToSelectedRuns}
              css={(theme) => ({ paddingLeft: theme.spacing.sm + theme.spacing.xs })}
            >
              <FormattedMessage
                defaultMessage="Filter chart to selected runs"
                description="Evaluation runs action to show only selected runs in the chart"
              />
              <DropdownMenu.ItemIndicator css={{ position: 'static', marginLeft: 'auto' }} />
            </DropdownMenu.CheckboxItem>
          )}
          {showCompareItem && (
            <DropdownMenu.Item
              componentId="mlflow.eval-runs.actions.compare"
              onClick={handleCompare}
              disabled={isCompareDisabled}
              disabledReason={
                <FormattedMessage
                  defaultMessage="Please select 2 runs to compare"
                  description="Tooltip for disabled compare action in evaluation runs table actions"
                />
              }
            >
              <FormattedMessage defaultMessage="Compare" description="Compare evaluation runs action" />
            </DropdownMenu.Item>
          )}
          <DropdownMenu.Item
            componentId="mlflow.eval-runs.actions.rename"
            onClick={() => setRenameModalVisible(true)}
            disabled={!runToRename}
            disabledReason={
              <FormattedMessage
                defaultMessage="Please select 1 run to rename"
                description="Tooltip for disabled rename action in evaluation runs table actions"
              />
            }
          >
            <FormattedMessage defaultMessage="Rename" description="Rename evaluation runs action" />
          </DropdownMenu.Item>
          {onDownloadSelectedRuns && !noRunsSelected && (
            <DropdownMenu.Item
              componentId="mlflow.eval-runs.actions.download-selected"
              onSelect={onDownloadSelectedRuns}
              disabled={isDownloadingSelectedRuns}
            >
              <FormattedMessage
                defaultMessage="Download {numRuns, plural, one {# selected run} other {# selected runs}}"
                description="Action to download selected evaluation runs as CSV"
                values={{ numRuns: selectedRunUuids.length }}
              />
            </DropdownMenu.Item>
          )}
          {/*
            The Trigger above is disabled when no runs are selected, so this item is normally
            unreachable in that state. We keep the item-level disabled guard (and tooltip, matching
            Compare) as defense-in-depth: it stays correct if the Trigger is ever re-enabled, and it
            prevents opening a "Delete 0 runs" modal.
          */}
          <DropdownMenu.Item
            componentId="mlflow.eval-runs.actions.delete"
            onClick={() => setDeleteModalVisible(true)}
            disabled={noRunsSelected}
            disabledReason={
              <FormattedMessage
                defaultMessage="Please select at least 1 run to delete"
                description="Tooltip for disabled delete action in evaluation runs table actions"
              />
            }
          >
            <FormattedMessage defaultMessage="Delete runs" description="Delete evaluation runs action" />
          </DropdownMenu.Item>
        </DropdownMenu.Content>
      </DropdownMenu.Root>
      <Modal
        componentId="mlflow.eval-runs.runs-delete-modal"
        visible={deleteModalVisible}
        onOk={handleDelete}
        okButtonProps={{ danger: true, loading: isLoading }}
        okText={<FormattedMessage defaultMessage="Delete" description="Delete evaluation runs modal button text" />}
        onCancel={() => {
          setDeleteModalVisible(false);
        }}
        cancelText={
          <FormattedMessage defaultMessage="Cancel" description="Delete evaluation runs cancel button text" />
        }
        confirmLoading={isLoading}
        title={
          <FormattedMessage
            defaultMessage="Delete {numRuns, plural, =1 {1 run} other {# runs}}"
            description="Delete evaluation runs modal title"
            values={{ numRuns: selectedRunUuids.length }}
          />
        }
      >
        <FormattedMessage
          defaultMessage="Are you sure you want to delete these runs?"
          description="Delete evaluation runs modal confirmation text"
        />
      </Modal>
      {runToRename && (
        <RenameRunModal
          isOpen={renameModalVisible}
          runUuid={runToRename.info.runUuid}
          runName={runToRename.info.runName}
          onClose={() => setRenameModalVisible(false)}
          onSuccess={() => {
            refetchRuns();
            setRenameModalVisible(false);
          }}
        />
      )}
    </>
  );
};
