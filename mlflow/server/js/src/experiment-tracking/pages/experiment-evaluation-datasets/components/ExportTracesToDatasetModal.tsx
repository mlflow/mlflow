import { Modal, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import type { IntlShape } from 'react-intl';
import { useCallback, useState } from 'react';
import { getModelTraceId } from '@databricks/web-shared/model-trace-explorer';
import type { ModelTrace } from '@databricks/web-shared/model-trace-explorer';
import { compact } from 'lodash';
import { extractDatasetInfoFromTraces } from '../utils/datasetUtils';
import { useUpsertDatasetRecordsMutation } from '../hooks/useUpsertDatasetRecordsMutation';
import { useFetchTraces } from '../hooks/useFetchTraces';
import Utils from '@mlflow/mlflow/src/common/utils/Utils';
import { Link } from '@mlflow/mlflow/src/common/utils/RoutingUtils';
import Routes from '@mlflow/mlflow/src/experiment-tracking/routes';
import { EMPTY_EVALUATION_DATASET_PICKER_STATE, EvaluationDatasetPicker } from './EvaluationDatasetPicker';
import type { EvaluationDatasetPickerState } from './EvaluationDatasetPicker';
import type { EvaluationDataset } from '../types';

// Long enough to reach the links; the playground's add-to-dataset toast uses the same.
const ADDED_TO_DATASETS_NOTIFICATION_DURATION_SECONDS = 10;

// Some callers, like the Gateway usage page, live outside the experiment, so the toast links to each dataset.
const displayAddedToDatasetsNotification = ({
  intl,
  experimentId,
  datasets,
  traceCount,
  skippedTraceCount,
}: {
  intl: IntlShape;
  experimentId: string;
  datasets: (EvaluationDataset & { updated: boolean })[];
  traceCount: number;
  skippedTraceCount: number;
}) => {
  const updatedExistingRecords = datasets.some((dataset) => dataset.updated);
  const hasMixedResults = updatedExistingRecords && datasets.some((dataset) => !dataset.updated);
  const datasetLinks = intl.formatList(
    datasets.map((dataset) => {
      const link = (
        <Link
          key={dataset.dataset_id}
          componentId="mlflow.export-traces-to-dataset-modal.success-toast.dataset-link"
          to={Routes.getExperimentPageDatasetDetailRoute(experimentId, dataset.dataset_id)}
        >
          {dataset.name}
        </Link>
      );
      return dataset.updated && datasets.length > 1
        ? intl.formatMessage(
            {
              defaultMessage: '{name} (updated)',
              description:
                'A dataset in the trace export success toast whose existing records with the same inputs were updated',
            },
            { name: link },
          )
        : link;
    }),
    { type: 'conjunction' },
  );
  // The upsert matches records on their inputs, so re-adding a trace updates its record rather than adding one.
  const message = hasMixedResults
    ? intl.formatMessage(
        {
          defaultMessage: 'Added or updated {traceCount, plural, one {# trace} other {# traces}} in {datasets}.',
          description:
            'Success toast after exporting traces to datasets with some new records and some updates; updated datasets are marked in the list of dataset links',
        },
        { traceCount, datasets: datasetLinks },
      )
    : updatedExistingRecords
      ? intl.formatMessage(
          {
            defaultMessage:
              'Saved {traceCount, plural, one {# trace} other {# traces}} to {datasets}. Existing records with the same inputs were updated instead of duplicated.',
            description:
              'Success toast after adding traces to evaluation datasets when some already had records with the same inputs; datasets is a list of dataset links',
          },
          { traceCount, datasets: datasetLinks },
        )
      : intl.formatMessage(
          {
            defaultMessage: 'Added {traceCount, plural, one {# trace} other {# traces}} to {datasets}.',
            description:
              'Success toast after adding traces to evaluation datasets; datasets is a list of dataset links',
          },
          { traceCount, datasets: datasetLinks },
        );
  const skippedTracesMessage =
    skippedTraceCount > 0
      ? intl.formatMessage(
          {
            defaultMessage:
              'Skipped {skippedTraceCount, plural, one {# incomplete or unavailable trace} other {# incomplete or unavailable traces}}.',
            description:
              'Appended to the add-to-evaluation-datasets success toast when some selected traces produced no dataset record',
          },
          { skippedTraceCount },
        )
      : null;

  Utils.displayGlobalInfoNotification(
    <span>
      {message}
      {skippedTracesMessage && ` ${skippedTracesMessage}`}
    </span>,
    ADDED_TO_DATASETS_NOTIFICATION_DURATION_SECONDS,
  );
};

export const ExportTracesToDatasetModal = ({
  experimentId,
  visible,
  setVisible,
  selectedTraceInfos,
}: {
  experimentId: string;
  visible: boolean;
  setVisible: (visible: boolean) => void;
  selectedTraceInfos: ModelTrace['info'][];
}) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();

  const traceIds = selectedTraceInfos.map((traceInfo) =>
    // hacky wrap just to get the id, as this util function expects
    // the full trace, which is not available in the trace table
    getModelTraceId({ info: traceInfo, data: { spans: [] } }),
  );
  const { isLoading: isLoadingTraces, refetch: refetchTraces } = useFetchTraces({
    traceIds,
    enabled: visible,
  });
  const [isExporting, setIsExporting] = useState(false);

  const [pickerState, setPickerState] = useState<EvaluationDatasetPickerState>(EMPTY_EVALUATION_DATASET_PICKER_STATE);
  const { selectedDatasets, hasMultiturnDataset, isCheckingMultiturn } = pickerState;

  const {
    upsertDatasetRecordsMutationAsync,
    invalidateAfterUpsert,
    isLoading: isUpsertingDatasetRecords,
  } = useUpsertDatasetRecordsMutation();

  const handleExport = useCallback(async () => {
    setIsExporting(true);
    try {
      // This modal stays mounted, so FETCH_TRACES can be from before the user
      // added expectations. Refetch at export time so the dataset snapshot
      // includes current assessments.
      const { data: freshTraces } = await refetchTraces({ throwOnError: true });
      const datasetRowsToExport = extractDatasetInfoFromTraces(compact(freshTraces));
      // Traces that could not be fetched, or that have no root span, produce no rows.
      if (datasetRowsToExport.length === 0) {
        Utils.displayGlobalErrorNotification(
          intl.formatMessage({
            defaultMessage: 'None of the selected traces could be added because they are incomplete or unavailable.',
            description: 'Error toast when none of the selected traces can be turned into evaluation dataset records',
          }),
        );
        return;
      }
      const results = await Promise.allSettled(
        selectedDatasets.map((dataset) =>
          upsertDatasetRecordsMutationAsync({
            datasetId: dataset.dataset_id,
            records: JSON.stringify(datasetRowsToExport),
          }),
        ),
      );
      const succeededDatasetIds = selectedDatasets.flatMap((dataset, index) =>
        results[index].status === 'fulfilled' ? [dataset.dataset_id] : [],
      );
      invalidateAfterUpsert(succeededDatasetIds);
      if (results.some((result) => result.status === 'rejected')) {
        throw new Error('Failed to add traces to datasets.');
      }
      setVisible(false);
      displayAddedToDatasetsNotification({
        intl,
        experimentId,
        datasets: selectedDatasets.map((dataset, index) => {
          const result = results[index];
          return { ...dataset, updated: result.status === 'fulfilled' && Boolean(result.value.updated_count) };
        }),
        traceCount: datasetRowsToExport.length,
        skippedTraceCount: selectedTraceInfos.length - datasetRowsToExport.length,
      });
    } catch {
      Utils.displayGlobalErrorNotification(
        intl.formatMessage({
          defaultMessage: 'Failed to add traces to datasets.',
          description: 'Error toast when adding traces to evaluation datasets fails',
        }),
      );
    } finally {
      setIsExporting(false);
    }
  }, [
    experimentId,
    selectedTraceInfos.length,
    selectedDatasets,
    upsertDatasetRecordsMutationAsync,
    invalidateAfterUpsert,
    refetchTraces,
    intl,
    setVisible,
  ]);

  return (
    <Modal
      componentId="mlflow.export-traces-to-dataset-modal"
      visible={visible}
      onCancel={() => setVisible(false)}
      okText={
        <FormattedMessage
          defaultMessage="{count, plural, =0 {Add to dataset} one {Add to dataset} other {Add to # datasets}}"
          description="Confirm-button label on the add-to-evaluation-datasets modal, reflecting how many datasets are selected"
          values={{ count: selectedDatasets.length }}
        />
      }
      okButtonProps={{
        disabled:
          isLoadingTraces || isExporting || selectedDatasets.length === 0 || hasMultiturnDataset || isCheckingMultiturn,
        loading: isUpsertingDatasetRecords || isExporting,
      }}
      onOk={handleExport}
      title={
        <FormattedMessage
          defaultMessage="Add to evaluation datasets"
          description="Title of the add-to-evaluation-datasets modal"
        />
      }
      zIndex={theme.options.zIndexBase + 10}
    >
      <div css={{ height: '500px', overflow: 'hidden' }}>
        <EvaluationDatasetPicker
          experimentId={experimentId}
          onStateChange={setPickerState}
          isLoadingExternal={isLoadingTraces}
        />
      </div>
    </Modal>
  );
};
