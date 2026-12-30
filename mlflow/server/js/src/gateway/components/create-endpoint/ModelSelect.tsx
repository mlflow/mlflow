import { useState, useRef, useMemo, useCallback, memo } from 'react';
import { Button, useDesignSystemTheme, FormUI, Tag, ModelsIcon } from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { ModelSelectorModal } from '../model-selector/ModelSelectorModal';
import { useModelsQuery } from '../../hooks/useModelsQuery';
import type { ProviderModel } from '../../types';
import { getModelCapabilities } from '../../utils/getModelCapabilities';

interface ModelSelectProps {
  provider: string;
  value: string;
  onChange: (model: string) => void;
  disabled?: boolean;
  error?: string;
  /** Component ID for telemetry (default: 'mlflow.gateway.model-select') */
  componentId?: string;
  /** Custom label for the select field. If not provided, defaults to "Model" */
  label?: React.ReactNode;
  /** If true, hides the model capabilities tags (Tools, Reasoning, Caching) */
  hideCapabilities?: boolean;
  /** Lifts the model selector modal above a raised host. See `ModelSelectorModalProps.zIndex`. */
  modalZIndex?: number;
}

export const ModelSelect = ({
  provider,
  value,
  onChange,
  disabled,
  error,
  componentId = 'mlflow.gateway.model-select',
  label,
  hideCapabilities,
  modalZIndex,
}: ModelSelectProps) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const domId = useRef(`model-select-${Math.random().toString(36).slice(2, 9)}`).current;
  const [isModalOpen, setIsModalOpen] = useState(false);

  // Fetch models to get the selected model's details
  const { data: models } = useModelsQuery({ provider: provider || undefined });
  const selectedModel = useMemo(() => models?.find((m) => m.model === value), [models, value]);

  const handleClick = useCallback(() => {
    if (!disabled && provider) {
      setIsModalOpen(true);
    }
  }, [disabled, provider]);

  const handleSelect = useCallback(
    (model: ProviderModel) => {
      onChange(model.model);
    },
    [onChange],
  );

  const handleClose = useCallback(() => {
    setIsModalOpen(false);
  }, []);

  return (
    <div>
      <FormUI.Label id={`${domId}-label`} htmlFor={domId}>
        {label ?? <FormattedMessage defaultMessage="Model" description="Label for model select field" />}
      </FormUI.Label>
      <Button
        id={domId}
        componentId={componentId}
        htmlType="button"
        disabled={disabled || !provider}
        onClick={handleClick}
        aria-haspopup="dialog"
        aria-expanded={isModalOpen}
        aria-labelledby={`${domId}-label ${domId}-value`}
        aria-invalid={Boolean(error)}
        aria-describedby={error ? `${domId}-error` : undefined}
        danger={Boolean(error)}
        icon={value ? <ModelsIcon /> : undefined}
        dangerouslyAppendWrapperCss={{ minWidth: 0, overflow: 'hidden' }}
        css={{
          marginTop: theme.spacing.sm,
          width: '100%',
          minWidth: 0,
          justifyContent: 'flex-start !important',
          textAlign: 'left',
        }}
      >
        <span
          id={`${domId}-value`}
          css={{
            overflow: 'hidden',
            textOverflow: 'ellipsis',
            whiteSpace: 'nowrap',
            color: disabled || !provider ? undefined : value ? theme.colors.textPrimary : theme.colors.textPlaceholder,
          }}
        >
          {value ||
            (!provider
              ? intl.formatMessage({
                  defaultMessage: 'Select a provider first',
                  description: 'Placeholder when no provider selected',
                })
              : intl.formatMessage({
                  defaultMessage: 'Click to select a model',
                  description: 'Placeholder for model selection',
                }))}
        </span>
      </Button>
      {error && <FormUI.Message id={`${domId}-error`} type="error" message={error} />}
      {selectedModel && !hideCapabilities && <ModelCapabilities model={selectedModel} />}
      <ModelSelectorModal
        isOpen={isModalOpen}
        onClose={handleClose}
        onSelect={handleSelect}
        provider={provider}
        initialValue={value}
        zIndex={modalZIndex}
      />
    </div>
  );
};

const ModelCapabilities = memo(function ModelCapabilities({ model }: { model: ProviderModel }) {
  const { theme } = useDesignSystemTheme();

  const capabilities = getModelCapabilities(model);

  if (capabilities.length === 0) {
    return null;
  }

  return (
    <div
      css={{
        marginTop: theme.spacing.xs,
        display: 'flex',
        alignItems: 'center',
        gap: theme.spacing.xs,
        flexWrap: 'wrap',
      }}
    >
      {capabilities.map((cap) => (
        <Tag key={cap} componentId="mlflow.gateway.model-select.capability">
          {cap}
        </Tag>
      ))}
    </div>
  );
});
