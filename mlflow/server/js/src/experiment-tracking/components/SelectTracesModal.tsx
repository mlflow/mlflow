import { Button, Modal, Tooltip } from '@databricks/design-system';
import { useCallback, useMemo, useState, type ReactNode } from 'react';
import { FormattedMessage } from 'react-intl';
import { useParams } from '../../common/utils/RoutingUtils';
import Routes from '../routes';
import { TracesV3Logs } from './experiment-page/components/traces-v3/TracesV3Logs';
import type { TracesTableColumn } from '@databricks/web-shared/genai-traces-table';
import {
  ActiveEvaluationContext,
  TRACE_ID_COLUMN_ID,
  TracesTableColumnType,
  SESSION_COLUMN_ID,
  GenAiTraceTableRowSelectionProvider,
  INPUTS_COLUMN_ID,
  RESPONSE_COLUMN_ID,
} from '@databricks/web-shared/genai-traces-table';
import { TracesV3DateSelector } from './experiment-page/components/traces-v3/TracesV3DateSelector';
import type { MonitoringFilters } from '../hooks/useMonitoringFilters';
import {
  MonitoringFiltersUpdateContext,
  useMonitoringFilters,
  useMonitoringFiltersTimeRange,
} from '../hooks/useMonitoringFilters';
import { MonitoringConfigProvider } from '../hooks/useMonitoringConfig';

/**
 * Default columns to show when selecting traces. Shows Session ID when grouping by session, otherwise Trace ID.
 */
const getDefaultSelectedColumns = (groupBySession: boolean) => (column: TracesTableColumn) => {
  if (column.type === TracesTableColumnType.ASSESSMENT || column.type === TracesTableColumnType.EXPECTATION) {
    return true;
  }

  const idColumn = groupBySession ? SESSION_COLUMN_ID : TRACE_ID_COLUMN_ID;
  return [idColumn, INPUTS_COLUMN_ID, RESPONSE_COLUMN_ID].includes(column.id);
};

interface SelectTracesModalProps {
  onClose?: () => void;
  onSuccess?: (traceIds: string[]) => void;
  maxTraceCount?: number;
  customDefaultSelectedColumns?: (column: TracesTableColumn) => boolean;
  initialTraceIdsSelected?: string[];
  defaultGroupBySession?: boolean;
  title?: ReactNode;
  renderConfirmLabel?: (count: number) => ReactNode;
  isSubmitting?: boolean;
}

const SelectTracesModalImpl = ({
  onClose,
  onSuccess,
  maxTraceCount,
  customDefaultSelectedColumns,
  initialTraceIdsSelected = [],
  defaultGroupBySession = false,
  title,
  renderConfirmLabel,
  isSubmitting = false,
}: SelectTracesModalProps) => {
  const { experimentId } = useParams();
  const timeRange = useMonitoringFiltersTimeRange();
  const [monitoringFilters] = useMonitoringFilters();

  const effectiveColumnSelector = useMemo(
    () => customDefaultSelectedColumns ?? getDefaultSelectedColumns(defaultGroupBySession),
    [customDefaultSelectedColumns, defaultGroupBySession],
  );

  // Provide isolated context for useActiveEvaluation to prevent the trace drawer
  // from rendering inside this modal. Instead, clicking a trace opens it in a new tab.
  const openTraceInNewTab = useCallback(
    (traceId: string | undefined) => {
      if (traceId && experimentId) {
        // Preserve the current time filter so the trace is visible in the new tab
        const startTimeLabel = monitoringFilters.startTimeLabel || 'LAST_7_DAYS';
        const params = new URLSearchParams({
          selectedEvaluationId: traceId,
          startTimeLabel,
        });
        if (startTimeLabel === 'CUSTOM') {
          if (monitoringFilters.startTime) {
            params.set('startTime', monitoringFilters.startTime);
          }
          if (monitoringFilters.endTime) {
            params.set('endTime', monitoringFilters.endTime);
          }
        }
        const basePath = Routes.getExperimentPageTracesTabRoute(experimentId);
        // TODO(BACKSYNC): Use utils for resolving workspace params when backsyncing to managed codebase
        window.open(`/#${basePath}?${params.toString()}`, '_blank');
      }
    },
    [experimentId, monitoringFilters],
  );
  const activeEvaluationContextValue = useMemo(
    () => ({
      selectedEvaluationId: undefined,
      setSelectedEvaluationId: openTraceInNewTab,
    }),
    [openTraceInNewTab],
  );

  const [rowSelection, setRowSelection] = useState<Record<string, boolean>>(
    initialTraceIdsSelected.reduce(
      (acc, traceId) => {
        acc[traceId] = true;
        return acc;
      },
      {} as Record<string, boolean>,
    ),
  );

  const handleOk = async () => {
    const selectedTraceIds = Object.entries(rowSelection)
      .filter(([_, isSelected]) => isSelected)
      .map(([traceId]) => traceId);
    onSuccess?.(selectedTraceIds);
  };

  const selectedCount = useMemo(() => {
    return Object.values(rowSelection).filter((isSelected) => isSelected).length;
  }, [rowSelection]);

  const isMaxTraceCountReached = useMemo(() => {
    if (!maxTraceCount) {
      return false;
    }

    return selectedCount > maxTraceCount;
  }, [maxTraceCount, selectedCount]);

  if (!experimentId) {
    return null;
  }

  return (
    <Modal
      visible
      title={
        title ?? <FormattedMessage defaultMessage="Select traces" description="Title for the select traces modal" />
      }
      componentId="mlflow.experiment-scorers.form.select-traces-modal"
      onCancel={isSubmitting ? undefined : onClose}
      css={{ width: '90% !important' }}
      size="wide"
      verticalSizing="maxed_out"
      footer={
        <>
          <Button
            componentId="mlflow.experiment-scorers.form.select-traces-modal.cancel"
            onClick={onClose}
            disabled={isSubmitting}
          >
            <FormattedMessage defaultMessage="Cancel" description="Cancel button in the select traces modal" />
          </Button>
          <Tooltip
            componentId="mlflow.experiment-scorers.form.select-traces-modal.ok-tooltip"
            content={
              isMaxTraceCountReached ? (
                <FormattedMessage
                  defaultMessage="Maximum of {max} traces can be selected"
                  description="Tooltip shown when too many traces are selected"
                  values={{ max: maxTraceCount }}
                />
              ) : undefined
            }
          >
            <Button
              componentId="mlflow.experiment-scorers.form.select-traces-modal.ok"
              type="primary"
              onClick={handleOk}
              disabled={selectedCount === 0 || isMaxTraceCountReached || isSubmitting}
              loading={isSubmitting}
            >
              {renderConfirmLabel?.(selectedCount) ?? (
                <FormattedMessage
                  defaultMessage="Select ({count})"
                  description="Confirm button in the select traces modal showing number of selected traces"
                  values={{ count: selectedCount }}
                />
              )}
            </Button>
          </Tooltip>
        </>
      }
    >
      <ActiveEvaluationContext.Provider value={activeEvaluationContextValue}>
        <GenAiTraceTableRowSelectionProvider rowSelection={rowSelection} setRowSelection={setRowSelection}>
          <TracesV3Logs
            disableActions
            experimentIds={[experimentId]}
            timeRange={timeRange}
            customDefaultSelectedColumns={effectiveColumnSelector}
            initialGroupBySession={defaultGroupBySession}
            // TODO: Move date selector to the toolbar in all callsites permanently
            toolbarAddons={<TracesV3DateSelector />}
          />
        </GenAiTraceTableRowSelectionProvider>
      </ActiveEvaluationContext.Provider>
    </Modal>
  );
};

export const SelectTracesModal = (props: SelectTracesModalProps) => {
  const [monitoringFilters, setMonitoringFilters] = useState<MonitoringFilters>({
    startTimeLabel: 'LAST_7_DAYS',
    startTime: undefined,
    endTime: undefined,
  });
  const contextValue = useMemo(
    () => ({ params: monitoringFilters, setParams: setMonitoringFilters, disableAutomaticInitialization: true }),
    [monitoringFilters, setMonitoringFilters],
  );
  return (
    <MonitoringConfigProvider>
      <MonitoringFiltersUpdateContext.Provider value={contextValue}>
        <SelectTracesModalImpl {...props} />
      </MonitoringFiltersUpdateContext.Provider>
    </MonitoringConfigProvider>
  );
};
