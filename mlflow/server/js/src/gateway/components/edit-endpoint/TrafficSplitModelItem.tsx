import {
  Button,
  ChevronDownIcon,
  ChevronRightIcon,
  FormUI,
  Tooltip,
  Typography,
  useDesignSystemTheme,
  TrashIcon,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { useState, useRef } from 'react';
import { GatewayInput } from '../common';
import type { TrafficSplitModel } from '../../hooks/useEditEndpointForm';
import { ProviderSelect } from '../create-endpoint/ProviderSelect';
import { ModelSelect } from '../create-endpoint/ModelSelect';
import { ApiKeyConfigurator } from '../model-configuration/components/ApiKeyConfigurator';
import { useApiKeyConfiguration } from '../model-configuration/hooks/useApiKeyConfiguration';
import type { ApiKeyConfiguration } from '../model-configuration/types';
import { formatProviderName } from '../../utils/providerUtils';

interface TrafficSplitModelItemProps {
  model: TrafficSplitModel;
  index: number;
  onModelChange: (index: number, updates: Partial<TrafficSplitModel>) => void;
  onWeightChange: (index: number, weight: number) => void;
  onRemove: (index: number) => void;
  componentId: string;
}

export const TrafficSplitModelItem = ({
  model,
  index,
  onModelChange,
  onWeightChange,
  onRemove,
  componentId,
}: TrafficSplitModelItemProps) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const domId = useRef(`traffic-split-${Math.random().toString(36).slice(2, 9)}`).current;
  const [isExpanded, setIsExpanded] = useState(!model.provider && !model.modelName);
  const [localWeightInput, setLocalWeightInput] = useState<{ weight: number; text: string | null }>({
    weight: model.weight,
    text: null,
  });

  // A form reset replaces the numeric weight without going through the input handler.
  if (!Object.is(localWeightInput.weight, model.weight)) {
    setLocalWeightInput({ weight: model.weight, text: null });
  }

  const weightInputValue = localWeightInput.text ?? (model.weight === 0 ? '' : String(model.weight));

  const { existingSecrets, isLoadingSecrets, authModes, defaultAuthMode, isLoadingProviderConfig } =
    useApiKeyConfiguration({
      provider: model.provider,
    });

  const apiKeyConfig: ApiKeyConfiguration = {
    mode: model.secretMode,
    existingSecretId: model.existingSecretId,
    newSecret: model.newSecret,
  };

  const handleApiKeyChange = (config: ApiKeyConfiguration) => {
    onModelChange(index, {
      secretMode: config.mode,
      existingSecretId: config.existingSecretId,
      newSecret: config.newSecret,
    });
  };

  const hasModelInfo = model.provider && model.modelName;

  return (
    <div
      css={{
        display: 'flex',
        flexDirection: 'column',
        gap: theme.spacing.md,
        padding: theme.spacing.md,
        border: `2px solid ${theme.colors.border}`,
        borderRadius: theme.borders.borderRadiusMd,
        backgroundColor: theme.colors.backgroundPrimary,
      }}
    >
      <div css={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm, flex: 1 }}>
          <Button
            componentId={`${componentId}.expand`}
            icon={isExpanded ? <ChevronDownIcon /> : <ChevronRightIcon />}
            onClick={() => setIsExpanded(!isExpanded)}
            size="small"
          />
          <FormUI.Label css={{ margin: 0, fontWeight: 'bold' }}>
            <FormattedMessage
              defaultMessage="Model {number}"
              description="Label for traffic split model"
              values={{ number: index + 1 }}
            />
          </FormUI.Label>
          {!isExpanded && hasModelInfo && (
            <Typography.Text
              css={{ fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace', color: theme.colors.textSecondary }}
            >
              {formatProviderName(model.provider)} / {model.modelName}
              <span css={{ marginLeft: theme.spacing.sm, color: theme.colors.actionTertiaryTextDefault }}>
                ({model.weight}%)
              </span>
            </Typography.Text>
          )}
        </div>
        <Tooltip
          componentId={`${componentId}.remove-tooltip`}
          content={intl.formatMessage({
            defaultMessage: 'Remove model',
            description: 'Tooltip for remove traffic split model button',
          })}
        >
          <Button componentId={`${componentId}.remove`} icon={<TrashIcon />} onClick={() => onRemove(index)} />
        </Tooltip>
      </div>

      {isExpanded && (
        <>
          <ProviderSelect
            value={model.provider}
            onChange={(provider) => {
              onModelChange(index, {
                provider,
                modelName: '',
                secretMode: 'new',
                existingSecretId: '',
                newSecret: {
                  name: '',
                  authMode: '',
                  secretFields: {},
                  configFields: {},
                },
              });
            }}
            componentId={`${componentId}.provider`}
          />

          <ModelSelect
            provider={model.provider}
            value={model.modelName}
            onChange={(modelName) => onModelChange(index, { modelName })}
            componentId={`${componentId}.model`}
          />

          <ApiKeyConfigurator
            value={apiKeyConfig}
            onChange={handleApiKeyChange}
            provider={model.provider}
            existingSecrets={existingSecrets}
            isLoadingSecrets={isLoadingSecrets}
            authModes={authModes}
            defaultAuthMode={defaultAuthMode}
            isLoadingProviderConfig={isLoadingProviderConfig}
            componentId={`${componentId}.api-key`}
          />

          <div css={{ width: 120 }}>
            <FormUI.Label htmlFor={`${domId}.weight`}>
              <FormattedMessage defaultMessage="Weight" description="Label for traffic split weight input" />
            </FormUI.Label>
            <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.xs }}>
              <GatewayInput
                id={`${domId}.weight`}
                componentId={`${componentId}.weight`}
                type="number"
                min={0}
                max={100}
                value={weightInputValue}
                onChange={(e) => {
                  const parsed = parseInt(e.target.value, 10);
                  const weight = Number.isNaN(parsed) ? 0 : parsed;
                  setLocalWeightInput({ weight, text: e.target.value });
                  onWeightChange(index, weight);
                }}
                css={{ width: '100%' }}
              />
              <span css={{ color: theme.colors.textSecondary }}>%</span>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
