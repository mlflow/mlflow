import { Button, DatabaseIcon, Tooltip } from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';
import { useState } from 'react';
import { CreateEvaluationDatasetModal } from '../../experiment-evaluation-datasets/components/CreateEvaluationDatasetModal';
import type { EvaluationDataset } from '../../experiment-evaluation-datasets/types';
import type { Dataset } from '../hooks/useDatasetsQueries';
import { useCanEditExperiment } from '../../../hooks/useCanEditExperiment';

/**
 * Trigger + modal for "Create dataset" on the v2 datasets list page. Wraps OSS's existing
 * `CreateEvaluationDatasetModal` with the button surface the v2 toolbar expects. The wrapped
 * modal owns its own success path (cache invalidation via `useCreateEvaluationDatasetMutation`),
 * so the `onSuccess` / `refetch` props from universe call sites are accepted but unused.
 * `onCreated` forwards the OSS dataset to picker callers so they can select it immediately.
 */
interface CreateDatasetButtonProps {
  experimentId: string;
  onCreated?: (dataset: EvaluationDataset) => void;
  onSuccess?: (dataset: Dataset) => void;
  refetch?: () => void;
  buttonText?: React.ReactNode;
  buttonProps?: Record<string, unknown>;
}

export const CreateDatasetButton = ({
  experimentId,
  onCreated,
  buttonText,
  buttonProps = {},
}: CreateDatasetButtonProps) => {
  const [open, setOpen] = useState(false);
  const canCreate = useCanEditExperiment(experimentId);
  const createButton = (
    <Button
      componentId="mlflow.eval-datasets-v2.create-dataset.button"
      icon={<DatabaseIcon />}
      type="primary"
      {...buttonProps}
      disabled={!canCreate || Boolean(buttonProps['disabled'])}
      onClick={() => setOpen(true)}
    >
      {buttonText ?? (
        <FormattedMessage
          defaultMessage="Create dataset"
          description="Button label that opens the create-dataset modal on the v2 datasets list"
        />
      )}
    </Button>
  );
  return (
    <>
      {canCreate ? (
        createButton
      ) : (
        <Tooltip
          componentId="mlflow.eval-datasets-v2.create-dataset.permission-tooltip"
          content={
            <FormattedMessage
              defaultMessage="Edit permission on this experiment is required to create a dataset."
              description="Tooltip explaining why dataset creation is disabled"
            />
          }
        >
          <span>{createButton}</span>
        </Tooltip>
      )}
      {open && (
        <CreateEvaluationDatasetModal
          visible
          experimentId={experimentId}
          onCancel={() => setOpen(false)}
          onCreated={onCreated}
        />
      )}
    </>
  );
};
