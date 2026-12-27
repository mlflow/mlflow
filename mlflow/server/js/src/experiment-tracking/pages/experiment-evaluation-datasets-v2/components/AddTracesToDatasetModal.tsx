import { FormattedMessage, useIntl } from 'react-intl';
import { useState } from 'react';
import { compact, isPlainObject } from 'lodash';
import { useQueryClient } from '@databricks/web-shared/query-client';
import { SelectTracesModal } from '../../../components/SelectTracesModal';
import { fetchDatasetTraces } from '../../experiment-evaluation-datasets/hooks/useFetchTraces';
import { useUpsertDatasetRecordsMutation } from '../../experiment-evaluation-datasets/hooks/useUpsertDatasetRecordsMutation';
import { extractDatasetInfoFromTraces } from '../../experiment-evaluation-datasets/utils/datasetUtils';
import { MAX_SELECTED_ITEM_COUNT } from '../../experiment-scorers/constants';
import type { DatasetNotifyApi } from '../hooks/useDatasetNotifications';
import { type DatasetRecord, listDatasetRecordsQueryKey } from '../hooks/useDatasetsQueries';
import { validateSchemaConsistency } from '../utils/datasetSchemaUtils';

interface AddTracesToDatasetModalProps {
  datasetId: string;
  datasetName?: string;
  notify: DatasetNotifyApi;
  onClose: () => void;
}

export const AddTracesToDatasetModal = ({ datasetId, datasetName, notify, onClose }: AddTracesToDatasetModalProps) => {
  const intl = useIntl();
  const queryClient = useQueryClient();
  const [isSubmitting, setIsSubmitting] = useState(false);
  const { upsertDatasetRecordsMutationAsync, invalidateAfterUpsert } = useUpsertDatasetRecordsMutation();
  const errorTitle = intl.formatMessage({
    defaultMessage: 'Could not add traces',
    description: 'Title for an error adding selected traces to an evaluation dataset',
  });

  const addTraces = async (traceIds: string[]) => {
    setIsSubmitting(true);
    try {
      const traces = await fetchDatasetTraces(traceIds);
      const records = extractDatasetInfoFromTraces(compact(traces)).filter((record) => isPlainObject(record.inputs));
      if (records.length === 0) {
        notify.error(
          intl.formatMessage({
            defaultMessage: 'The selected traces are unavailable or have no record inputs.',
            description: 'Detail when none of the traces selected for import can become evaluation dataset records',
          }),
          errorTitle,
        );
        return;
      }

      // Match the record editor: validate the combined dataset against the latest server records.
      const recordsKey = listDatasetRecordsQueryKey(datasetId);
      await queryClient.refetchQueries({ queryKey: recordsKey });
      const existingRecords = queryClient.getQueryData<DatasetRecord[]>(recordsKey) ?? [];
      validateSchemaConsistency([
        ...existingRecords,
        ...records.map((record, index) => ({
          dataset_record_id: `imported-${index}`,
          inputs: record.inputs,
        })),
      ]);

      const result = await upsertDatasetRecordsMutationAsync({ datasetId, records: JSON.stringify(records) });
      invalidateAfterUpsert([datasetId]);
      const skipped = traceIds.length - records.length;
      notify.success(
        <FormattedMessage
          defaultMessage="Saved {count, plural, one {# trace} other {# traces}} to the dataset"
          description="Success toast when traces are added to the open evaluation dataset"
          values={{ count: records.length }}
        />,
        result.updated_count || skipped > 0 ? (
          <>
            {result.updated_count ? (
              <div>
                <FormattedMessage
                  defaultMessage="Existing records with the same inputs were updated."
                  description="Trace import success toast detail when matching evaluation dataset records were updated"
                />
              </div>
            ) : null}
            {skipped > 0 && (
              <div>
                <FormattedMessage
                  defaultMessage="Skipped {count, plural, one {# incomplete trace} other {# incomplete traces}}."
                  description="Trace import success toast detail for unavailable or incomplete traces skipped during import"
                  values={{ count: skipped }}
                />
              </div>
            )}
          </>
        ) : undefined,
      );
      onClose();
    } catch (error) {
      notify.error(error, errorTitle);
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <SelectTracesModal
      title={
        datasetName ? (
          <FormattedMessage
            defaultMessage="Add traces to {name}"
            description="Title of the trace picker for adding records to a named evaluation dataset"
            values={{ name: datasetName }}
          />
        ) : (
          <FormattedMessage
            defaultMessage="Add traces to dataset"
            description="Title of the trace picker for adding records to an unnamed evaluation dataset"
          />
        )
      }
      renderConfirmLabel={(count) => (
        <FormattedMessage
          defaultMessage="Add ({count})"
          description="Confirm button in the dataset trace picker, showing the number of selected traces"
          values={{ count }}
        />
      )}
      maxTraceCount={MAX_SELECTED_ITEM_COUNT}
      isSubmitting={isSubmitting}
      onClose={onClose}
      onSuccess={addTraces}
    />
  );
};
