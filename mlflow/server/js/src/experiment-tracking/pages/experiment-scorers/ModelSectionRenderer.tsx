import React, { useCallback, useState } from 'react';
import type { Control, UseFormSetValue } from 'react-hook-form';
import { Controller, useWatch } from 'react-hook-form';
import { Typography, Input, FormUI } from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';
import { useQueryClient } from '@databricks/web-shared/query-client';
import { type ScorerFormMode, SCORER_FORM_MODE } from './constants';
import { EndpointSelector } from '../../components/EndpointSelector';
import {
  ModelProvider,
  getModelProvider,
  isExplicitGatewayModel,
  getEndpointNameFromGatewayModel,
  formatGatewayModelFromEndpoint,
} from '../../../gateway/utils/gatewayUtils';
import { useExperimentIds } from '../../components/experiment-page/hooks/useExperimentIds';
import { SERVER_FEATURE_KEYS, useFeatureEnabled } from '../../hooks/useServerInfo';
import type { LLMScorerFormData } from './LLMScorerFormRenderer';

export interface ModelSectionRendererProps {
  mode: ScorerFormMode;
  control: Control<LLMScorerFormData>;
  setValue: UseFormSetValue<LLMScorerFormData>;
  onUserSelect?: (fieldName: keyof LLMScorerFormData, value: string) => void;
}

export const ModelSectionRenderer: React.FC<ModelSectionRendererProps> = ({
  mode,
  control,
  setValue,
  onUserSelect,
}) => {
  const isGatewayEnabled = useFeatureEnabled(SERVER_FEATURE_KEYS.GATEWAY);
  const queryClient = useQueryClient();
  const [experimentId] = useExperimentIds();

  const currentModel = useWatch({ control, name: 'model' });
  const currentEndpointName = getEndpointNameFromGatewayModel(currentModel);

  // When the endpoint name from the scorer doesn't match any loaded endpoint
  // (e.g., after a rename), invalidate the scorers cache to refetch from the backend.
  // The backend re-resolves the stored endpoint ID to the current name.
  const handleEndpointNotFound = useCallback(() => {
    if (!experimentId) {
      return;
    }
    queryClient.invalidateQueries(['mlflow', 'scheduled-scorers', experimentId]);
  }, [queryClient, experimentId]);

  const [modelProviderState, setModelProvider] = useState<ModelProvider>(() => getModelProvider(currentModel));
  // In DISPLAY mode, always derive from the actual model value since it's read-only.
  // In CREATE/EDIT mode, use state so users can toggle between input modes while editing.
  const modelProvider = mode === SCORER_FORM_MODE.DISPLAY ? getModelProvider(currentModel) : modelProviderState;

  const handleSwitchProvider = (targetProvider: ModelProvider) => {
    setModelProvider(targetProvider);
    setValue('model', '', { shouldValidate: true, shouldDirty: true });
    // Toggle automatic evaluation based on model provider:
    // - Disable when switching to non-gateway model (automatic evaluation only works with gateway)
    // - Re-enable when switching back to gateway model
    if (targetProvider === ModelProvider.OTHER) {
      setValue('sampleRate', 0);
    } else if (targetProvider === ModelProvider.GATEWAY) {
      setValue('sampleRate', 100);
    }
  };

  const stopPropagationClick = (e: React.MouseEvent) => {
    e.stopPropagation();
  };

  const isReadOnly = mode === SCORER_FORM_MODE.DISPLAY;

  if (modelProvider === ModelProvider.OTHER) {
    return (
      <div css={{ display: 'flex', flexDirection: 'column' }}>
        <FormUI.Label htmlFor="mlflow-experiment-scorers-model" required>
          <FormattedMessage defaultMessage="Model" description="Section header for model selection" />
        </FormUI.Label>
        <FormUI.Hint>
          <FormattedMessage
            defaultMessage="Enter a model identifier (e.g., openai:/gpt-4.1-mini). Scorers using direct models must configure API keys in your local environment."
            description="Hint text for direct model input"
          />
        </FormUI.Hint>
        <Controller
          name="model"
          control={control}
          rules={{ required: true }}
          render={({ field }) => (
            <Input
              {...field}
              componentId="mlflow.experiment-scorers.model-input"
              id="mlflow-experiment-scorers-model"
              disabled={isReadOnly}
              placeholder="openai:/gpt-4.1-mini"
              css={{ marginTop: 'var(--db-space-2)' }}
              onClick={stopPropagationClick}
            />
          )}
        />
        {!isReadOnly && isGatewayEnabled && (
          <div css={{ marginTop: 'var(--db-space-2)' }}>
            <Typography.Link
              componentId="mlflow.experiment-scorers.switch-to-endpoint-link"
              onClick={() => handleSwitchProvider(ModelProvider.GATEWAY)}
              css={{ cursor: 'pointer' }}
            >
              <FormattedMessage
                defaultMessage="← Use an endpoint instead"
                description="Link to switch from direct model to endpoint selection"
              />
            </Typography.Link>
          </div>
        )}
      </div>
    );
  }

  return (
    <div css={{ display: 'flex', flexDirection: 'column' }}>
      <FormUI.Label htmlFor="mlflow-experiment-scorers-model" required>
        <FormattedMessage defaultMessage="Model" description="Section header for model selection" />
      </FormUI.Label>
      <FormUI.Hint>
        {isGatewayEnabled ? (
          <FormattedMessage
            defaultMessage="Select an endpoint to use for this judge."
            description="Hint text for endpoint selection"
          />
        ) : (
          <FormattedMessage
            defaultMessage="AI Gateway is disabled on this server."
            description="Hint explaining why endpoint selection is unavailable"
          />
        )}
      </FormUI.Hint>
      <Controller
        name="model"
        control={control}
        rules={{ required: true }}
        render={() => (
          <div css={{ marginTop: 'var(--db-space-2)' }} onClick={stopPropagationClick}>
            {isGatewayEnabled ? (
              <EndpointSelector
                currentEndpointName={currentEndpointName}
                onEndpointSelect={(endpointName) => {
                  const modelValue = formatGatewayModelFromEndpoint(endpointName);
                  setValue('model', modelValue, { shouldValidate: true, shouldDirty: true });
                  onUserSelect?.('model', modelValue);
                }}
                disabled={isReadOnly}
                componentIdPrefix="mlflow.experiment-scorers.endpoint"
                onEndpointNotFound={handleEndpointNotFound}
              />
            ) : (
              isExplicitGatewayModel(currentModel) && <Typography.Text>{currentModel}</Typography.Text>
            )}
          </div>
        )}
      />
      {!isReadOnly && (
        <div css={{ marginTop: 'var(--db-space-2)' }}>
          <Typography.Text color="secondary" size="sm">
            <FormattedMessage
              defaultMessage="Or {enterManually}"
              description="Text with link to switch to direct model identifier input"
              values={{
                enterManually: (
                  <Typography.Link
                    componentId="mlflow.experiment-scorers.switch-to-manual-link"
                    onClick={() => handleSwitchProvider(ModelProvider.OTHER)}
                    css={{ cursor: 'pointer' }}
                  >
                    <FormattedMessage
                      defaultMessage="enter a model identifier"
                      description="Link text to switch to direct model identifier input"
                    />
                  </Typography.Link>
                ),
              }}
            />
          </Typography.Text>
        </div>
      )}
    </div>
  );
};
