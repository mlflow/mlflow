import { CreateDatasetButton } from '../../experiment-evaluation-datasets-v2/components/CreateDatasetModal';
import type { EvaluationDataset } from '../types';

export const CreateEvaluationDatasetButton = ({
  experimentId,
  onCreated,
}: {
  experimentId: string;
  onCreated?: (dataset: EvaluationDataset) => void;
}) => {
  return (
    <CreateDatasetButton
      experimentId={experimentId}
      onCreated={onCreated}
      buttonProps={{
        componentId: 'mlflow.eval-datasets.create-dataset-button',
        type: 'default',
        css: { width: 'min-content' },
      }}
    />
  );
};
