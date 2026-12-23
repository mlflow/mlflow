import { Alert, Button, Empty, LegacySkeleton, PageWrapper, TrashIcon } from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';
import { useMutation } from '../../../common/utils/reactQueryHooks';
import { ErrorWrapper } from '../../../common/utils/ErrorWrapper';
import { useGetExperimentQuery } from '../../hooks/useExperimentQuery';
import { MlflowService } from '../../sdk/MlflowService';
import { useInvalidateExperimentList } from '../experiment-page/hooks/useExperimentListQuery';

const ExperimentTrashedState = ({
  experimentId,
  refetch,
}: {
  experimentId: string;
  refetch: () => Promise<unknown>;
}) => {
  const invalidateExperimentList = useInvalidateExperimentList();
  const {
    mutate: restore,
    isLoading,
    isError,
    error,
  } = useMutation({
    mutationFn: async () => {
      try {
        await MlflowService.restoreExperiment({ experiment_id: experimentId });
      } finally {
        // Another user may have restored this experiment while the trash view was open.
        invalidateExperimentList();
        await refetch();
      }
    },
  });

  return (
    <div css={{ display: 'grid', placeContent: 'center', width: '100%', flex: 1, minHeight: 400 }}>
      <Empty
        image={<TrashIcon />}
        title={
          <FormattedMessage
            defaultMessage="Experiment in the trash"
            description="Title shown when a detail page belongs to a deleted experiment"
          />
        }
        description={
          <FormattedMessage
            defaultMessage="Restore this experiment to open it again."
            description="Instructions for opening a deleted experiment"
          />
        }
        button={
          <Button
            componentId="mlflow.experiment-trash.restore"
            type="primary"
            loading={isLoading}
            disabled={isLoading}
            onClick={() => restore()}
          >
            <FormattedMessage defaultMessage="Restore" description="Action that restores a deleted MLflow experiment" />
          </Button>
        }
      />
      {isError && (
        <Alert
          componentId="mlflow.experiment-trash.restore-error"
          type="error"
          closable={false}
          message={
            (error instanceof ErrorWrapper && error.is4xxError() && error.getMessageField()) || (
              <FormattedMessage
                defaultMessage="Could not reopen this experiment. Try again."
                description="Error shown when restoring or reloading a deleted experiment fails"
              />
            )
          }
        />
      )}
    </div>
  );
};

export const ExperimentTrashGate = ({ experimentId, children }: React.PropsWithChildren<{ experimentId?: string }>) => {
  // A prior visit may have cached the experiment before it was deleted.
  const { data, loading, refetch } = useGetExperimentQuery({
    experimentId,
    options: { fetchPolicy: 'cache-and-network' },
  });

  if (experimentId && loading && !data) {
    return (
      <PageWrapper>
        <LegacySkeleton />
      </PageWrapper>
    );
  }

  if (experimentId && data?.lifecycleStage === 'deleted') {
    return <ExperimentTrashedState experimentId={experimentId} refetch={refetch} />;
  }

  return <>{children}</>;
};
