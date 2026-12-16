import { useCallback, useMemo } from 'react';
import { noop } from 'lodash';
import { ParagraphSkeleton, Typography } from '@databricks/design-system';
import { useIntl } from 'react-intl';
import { useLocalStorage } from '@databricks/web-shared/hooks';
// Not re-exported from the genai-traces-table barrel in OSS — import from its module.
import { getExperimentIdFromTraceLocation } from '@databricks/web-shared/genai-traces-table/utils/TraceUtils';
import type { ModelTraceInfoV3 } from '@databricks/web-shared/model-trace-explorer';
import type { TraceTableColumn } from '@databricks/web-shared/traces-table';
import { Link } from '../../common/utils/RoutingUtils';
import Routes from '../../experiment-tracking/routes';
import { useGetExperimentQuery } from '../../experiment-tracking/hooks/useExperimentQuery';
import type { TracesV4ColumnGroup } from '../../experiment-tracking/components/experiment-page/components/traces-v4/components/TracesV4DisplayButton';

// Stored column widths and visibility are keyed by these values, so they keep their MCP registry names.
export const EXPERIMENT_COLUMN_ID = 'mcp:experiment';
const EXPERIMENT_COLUMN_STORAGE_KEY_PREFIX = 'mlflow.mcp-registry.traces.experiment-column';

const EXPERIMENT_COLUMN_STORAGE_VERSION = 1;

const EXPERIMENT_COLUMN_SIZING = { size: 180, minSize: 100, maxSize: 480 } as const;

const ExperimentLink = ({ experimentId }: { experimentId: string }) => {
  const intl = useIntl();
  const { data: experiment, loading } = useGetExperimentQuery({ experimentId });
  if (loading) {
    return <ParagraphSkeleton />;
  }
  // An experiment whose name can't be read may not exist here either, so its id is not linked.
  if (!experiment?.name) {
    return (
      <Typography.Text title={experimentId} ellipsis css={{ maxWidth: '100%' }}>
        {experimentId}
      </Typography.Text>
    );
  }
  const { name } = experiment;
  return (
    // The link stays inline, so a click beside the name opens the row's trace or session instead. `maxWidth` lets
    // the name truncate inside the cell.
    <Typography.Text ellipsis css={{ maxWidth: '100%' }}>
      <Link
        componentId="mlflow.mcp_registry.detail.traces.experiment_link"
        to={Routes.getExperimentPageTracesTabRoute(experimentId)}
        title={name}
        aria-label={intl.formatMessage(
          {
            defaultMessage: 'Open experiment {name}',
            description:
              'Accessible name of the link in the Experiment column of a traces table listing traces from many experiments, which opens the Traces page of the experiment a trace was logged to',
          },
          { name },
        )}
        // Keeps the click from also opening the row's trace drawer or session.
        onClick={(event) => event.stopPropagation()}
      >
        {name}
      </Link>
    </Typography.Text>
  );
};

const ExperimentCell = ({ trace }: { trace: ModelTraceInfoV3 }) => {
  const experimentId = getExperimentIdFromTraceLocation(trace.trace_location);
  if (!experimentId) {
    return <Typography.Text color="secondary">-</Typography.Text>;
  }
  return <ExperimentLink experimentId={experimentId} />;
};

/**
 * Outside the saved column order, so it can't be dragged and takes no drop, and the Display menu lists it as a
 * group of its own so it can be shown again.
 */
export const useWorkspaceTracesExperimentColumn = (persistenceId: string) => {
  const intl = useIntl();
  const [isVisible, setIsVisible] = useLocalStorage<boolean>({
    key: `${EXPERIMENT_COLUMN_STORAGE_KEY_PREFIX}.${persistenceId}`,
    version: EXPERIMENT_COLUMN_STORAGE_VERSION,
    initialValue: true,
  });

  const label = intl.formatMessage({
    defaultMessage: 'Experiment',
    description:
      'Header of the column of a traces table listing traces from many experiments, showing the experiment each trace was logged to',
  });

  const columnDef = useMemo<TraceTableColumn>(
    () => ({
      id: EXPERIMENT_COLUMN_ID,
      header: label,
      ...EXPERIMENT_COLUMN_SIZING,
      enableReordering: false,
      cell: ({ row }) => <ExperimentCell trace={row.original} />,
      // The view groups sessions per experiment, so any one trace names the experiment of the whole session.
      renderSessionCell: (traces) => <ExperimentCell trace={traces[0]} />,
      sessionCellIsAggregate: false,
    }),
    [label],
  );

  const hide = useCallback(() => setIsVisible(false), [setIsVisible]);
  const reset = useCallback(() => setIsVisible(true), [setIsVisible]);

  const columnGroup = useMemo<TracesV4ColumnGroup>(
    () => ({
      label,
      componentId: 'mlflow.mcp_registry.detail.traces.column_selector.experiment',
      options: [{ id: EXPERIMENT_COLUMN_ID, label }],
      visibleIds: isVisible ? [EXPERIMENT_COLUMN_ID] : [],
      onToggle: noop,
      onToggleAll: setIsVisible,
      headerOnly: true,
    }),
    [label, isVisible, setIsVisible],
  );

  return { columnDef, isVisible, hide, reset, columnGroup };
};
