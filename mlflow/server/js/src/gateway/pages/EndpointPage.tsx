import { useParams } from '../../common/utils/RoutingUtils';
import { withErrorBoundary } from '../../common/utils/withErrorBoundary';
import ErrorUtils from '../../common/utils/ErrorUtils';
import { FormProvider } from 'react-hook-form';
import { useEditEndpointForm, getReadableErrorMessage } from '../hooks/useEditEndpointForm';
import { EditEndpointFormRenderer } from '../components/edit-endpoint/EditEndpointFormRenderer';

// Remounted per endpoint, so per-endpoint state (e.g. a pending tracing-mode change or its
// error) never carries over to another endpoint.
const EndpointPage = () => {
  const { endpointId } = useParams<{ endpointId: string }>();
  return <EndpointPageContent key={endpointId} endpointId={endpointId ?? ''} />;
};

const EndpointPageContent = ({ endpointId }: { endpointId: string }) => {
  const {
    form,
    isLoadingEndpoint,
    isSubmitting,
    loadError,
    mutationError,
    tracingModeError,
    endpoint,
    existingEndpoints,
    isFormComplete,
    hasChanges,
    handleSubmit,
    handleCancel,
    handleNameUpdate,
    tracingMode,
    handleTracingModeUpdate,
  } = useEditEndpointForm(endpointId);

  return (
    <FormProvider {...form}>
      <EditEndpointFormRenderer
        form={form}
        isLoadingEndpoint={isLoadingEndpoint}
        isSubmitting={isSubmitting}
        loadError={loadError}
        mutationError={mutationError}
        errorMessage={getReadableErrorMessage(mutationError)}
        endpoint={endpoint}
        existingEndpoints={existingEndpoints}
        isFormComplete={isFormComplete}
        hasChanges={hasChanges}
        onSubmit={handleSubmit}
        onCancel={handleCancel}
        onNameUpdate={handleNameUpdate}
        tracingMode={tracingMode}
        tracingModeErrorMessage={getReadableErrorMessage(tracingModeError, {
          entityType: 'endpoint',
          action: 'updating',
        })}
        onTracingModeUpdate={handleTracingModeUpdate}
      />
    </FormProvider>
  );
};

export default withErrorBoundary(ErrorUtils.mlflowServices.EXPERIMENTS, EndpointPage);
