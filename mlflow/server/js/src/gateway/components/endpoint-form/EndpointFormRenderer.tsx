import { useMemo, useCallback } from 'react';
import { Alert, Button, FormUI, Tooltip, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { GatewayInput } from '../common';
import { FormattedMessage, useIntl } from 'react-intl';
import { Controller, useFormContext, useWatch } from 'react-hook-form';
import { ProviderSelect } from '../create-endpoint';
import { ModelSelect } from '../create-endpoint/ModelSelect';
import { UsageTrackingConfigurator } from '../edit-endpoint/UsageTrackingConfigurator';
import { RateLimitsConfigurator } from '../edit-endpoint/RateLimitsConfigurator';
import { ApiKeyConfigurator } from '../model-configuration/components/ApiKeyConfigurator';
import { useApiKeyConfiguration } from '../model-configuration/hooks/useApiKeyConfiguration';
import type { ApiKeyConfiguration, SecretMode } from '../model-configuration/types';
import { formatProviderName } from '../../utils/providerUtils';
import { LongFormSection } from '../../../common/components/long-form/LongFormSection';
import { LongFormSummary } from '../../../common/components/long-form/LongFormSummary';
import { AssistantAwareActionBar } from '../../../common/components/AssistantAwareActionBar';
import type { CodingAgentType, ProviderModel, SecretInfo } from '../../types';
import { formatTokens, formatCost } from '../../utils/formatters';
import { getModelCapabilities } from '../../utils/getModelCapabilities';
import type { CreateEndpointFormData } from '../../hooks/useCreateEndpointForm';
import { useModelsQuery } from '../../hooks/useModelsQuery';
import { useCreateEndpointFormComplete, CODING_AGENT_LABELS } from '../../hooks/useCreateEndpointForm';

const LONG_FORM_TITLE_WIDTH = 200;

export type EndpointFormData = CreateEndpointFormData;

export interface EndpointFormRendererProps {
  /** Whether this is editing an existing endpoint (affects button labels, etc.) */
  mode: 'create' | 'edit';
  /** Whether the form is submitting */
  isSubmitting: boolean;
  /** Error to display */
  error: Error | null;
  /** User-friendly error message */
  errorMessage: string | null;
  /** Callback to reset errors when user makes changes */
  resetErrors: () => void;
  /** Whether any fields have changed from their initial values (edit mode only) */
  hasChanges?: boolean;
  /** Hides model/connections fields; must match the hook's codingAgent option. */
  codingAgent?: CodingAgentType;
  /** Form submission handler */
  onSubmit: (values: EndpointFormData) => Promise<void>;
  /** Cancel handler */
  onCancel: () => void;
  /** Handler for name field blur (for duplicate checking) */
  onNameBlur: () => void;
  /** Component ID prefix for telemetry */
  componentId?: string;
  /** When true, adapts layout for use inside containers like modals */
  embedded?: boolean;
  /** Keep the provider fixed when creating an endpoint for a specific evaluator. */
  providerDisabled?: boolean;
  /** Lifts the model selector modal above a raised host. See `ModelSelectorModalProps.zIndex`. */
  modelSelectorZIndex?: number;
}

/**
 * Endpoint creation form shared by the full page and modal.
 * Completeness follows useCreateEndpointForm; existing endpoints use
 * EditEndpointFormRenderer and its separate editing rules.
 *
 * This component expects to be wrapped in a FormProvider by the parent.
 * Page-level concerns (breadcrumbs, page wrapper, loading/error states) should be
 * handled by the parent to allow this form to be reused in different contexts
 * (full page, modal, etc.).
 */

export const EndpointFormRenderer = ({
  mode,
  isSubmitting,
  error,
  errorMessage,
  resetErrors,
  hasChanges = true,
  codingAgent,
  onSubmit,
  onCancel,
  onNameBlur,
  componentId = `mlflow.gateway.endpoint`,
  embedded = false,
  providerDisabled = false,
  modelSelectorZIndex,
}: EndpointFormRendererProps) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const form = useFormContext<EndpointFormData>();

  const provider = useWatch({ control: form.control, name: 'provider' });

  return (
    <>
      {error && (
        <div css={{ padding: embedded ? 0 : `0 ${theme.spacing.md}px` }}>
          <Alert
            componentId={`${componentId}.error`}
            closable={false}
            message={errorMessage}
            type="error"
            css={{ marginBottom: theme.spacing.md }}
          />
        </div>
      )}

      <div
        css={{
          flex: 1,
          display: 'flex',
          gap: theme.spacing.md,
          padding: embedded ? 0 : `0 ${theme.spacing.md}px`,
          overflow: 'auto',
          '@media (max-width: 1023px)': {
            flexDirection: 'column',
          },
        }}
      >
        {/* Main form column */}
        <div
          css={{
            flexGrow: 1,
            maxWidth: 900,
            minWidth: 0,
            '@media (max-width: 1023px)': {
              maxWidth: '100%',
            },
          }}
        >
          {/* Name Section */}
          <LongFormSection
            titleWidth={LONG_FORM_TITLE_WIDTH}
            title={intl.formatMessage({
              defaultMessage: 'Name',
              description: 'Section title for endpoint name',
            })}
            css={embedded ? { paddingTop: 0 } : undefined}
          >
            <Controller
              control={form.control}
              name="name"
              rules={{ required: 'Name is required' }}
              render={({ field, fieldState }) => (
                <div>
                  <GatewayInput
                    id={`${componentId}.name`}
                    componentId={`${componentId}.name`}
                    {...field}
                    onChange={(e) => {
                      field.onChange(e);
                      form.clearErrors('name');
                      if (error) resetErrors();
                    }}
                    onBlur={() => {
                      field.onBlur();
                      onNameBlur();
                    }}
                    placeholder={intl.formatMessage({
                      defaultMessage: 'my-endpoint',
                      description: 'Placeholder for endpoint name input',
                    })}
                    validationState={fieldState.error ? 'error' : undefined}
                  />
                  {fieldState.error && <FormUI.Message type="error" message={fieldState.error.message} />}
                </div>
              )}
            />
          </LongFormSection>

          {/* Usage Tracking Section (only in create mode) */}
          {mode === 'create' && (
            <LongFormSection
              titleWidth={LONG_FORM_TITLE_WIDTH}
              title={intl.formatMessage({
                defaultMessage: 'Usage Tracking',
                description: 'Section title for usage tracking configuration',
              })}
            >
              <Controller
                control={form.control}
                name="usageTracking"
                render={({ field }) => (
                  <UsageTrackingConfigurator
                    value={field.value}
                    onChange={field.onChange}
                    componentId="mlflow.gateway.create-endpoint.usage-tracking"
                  />
                )}
              />
            </LongFormSection>
          )}

          {/* Rate Limits Section (only in create mode) */}
          {mode === 'create' && (
            <LongFormSection
              titleWidth={LONG_FORM_TITLE_WIDTH}
              title={intl.formatMessage({
                defaultMessage: 'Rate Limits',
                description: 'Section title for request rate limits configuration',
              })}
            >
              <Controller
                control={form.control}
                name="rateLimits"
                render={({ field }) => (
                  <RateLimitsConfigurator
                    value={field.value ?? []}
                    onChange={field.onChange}
                    componentId="mlflow.gateway.create-endpoint.rate-limits"
                  />
                )}
              />
            </LongFormSection>
          )}

          {/* Model Section — hidden for coding agents (values are pre-filled) */}
          {codingAgent ? (
            <LongFormSection
              titleWidth={LONG_FORM_TITLE_WIDTH}
              title={intl.formatMessage({
                defaultMessage: 'Model',
                description: 'Section title for model configuration',
              })}
              hideDivider
            >
              <Alert
                componentId={`${componentId}.coding-agent-info`}
                closable={false}
                type="info"
                message={intl.formatMessage(
                  {
                    defaultMessage:
                      '{agentName} uses its own credentials, so no API key is required. The provider and model are pre-configured.',
                    description: 'Info message shown on coding agent endpoint creation form',
                  },
                  { agentName: CODING_AGENT_LABELS[codingAgent] ?? codingAgent },
                )}
              />
            </LongFormSection>
          ) : (
            <LongFormSection
              titleWidth={LONG_FORM_TITLE_WIDTH}
              title={intl.formatMessage({
                defaultMessage: 'Model',
                description: 'Section title for model configuration',
              })}
              hideDivider
            >
              <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.md }}>
                <Controller
                  control={form.control}
                  name="provider"
                  rules={{ required: 'Provider is required' }}
                  render={({ field, fieldState }) => (
                    <ProviderSelect
                      disabled={providerDisabled}
                      value={field.value}
                      onChange={(value) => {
                        field.onChange(value);
                        form.setValue('modelName', '');
                        form.setValue('existingSecretId', '');
                        form.setValue('secretMode', 'new');
                        form.setValue('newSecret', {
                          name: '',
                          authMode: '',
                          secretFields: {},
                          configFields: {},
                        });
                      }}
                      error={fieldState.error?.message}
                      componentId={`${componentId}.provider`}
                    />
                  )}
                />
                <Controller
                  control={form.control}
                  name="modelName"
                  rules={{ required: 'Model is required' }}
                  render={({ field, fieldState }) => (
                    <ModelSelect
                      provider={provider}
                      value={field.value}
                      onChange={field.onChange}
                      error={fieldState.error?.message}
                      componentId={`${componentId}.model`}
                      modalZIndex={modelSelectorZIndex}
                    />
                  )}
                />

                {/* Connections subsection - nested within Model */}
                {provider && (
                  <div css={{ marginTop: theme.spacing.sm }}>
                    <Typography.Text bold css={{ display: 'block', marginBottom: theme.spacing.sm }}>
                      <FormattedMessage
                        defaultMessage="Connections"
                        description="Subsection header for API key configuration"
                      />
                    </Typography.Text>
                    <EndpointApiKeyConfigurator componentId={componentId} />
                  </div>
                )}
              </div>
            </LongFormSection>
          )}
        </div>

        {/* Summary sidebar */}
        <div
          css={{
            flexShrink: 0,
            width: 360,
            position: 'sticky',
            top: 0,
            alignSelf: 'flex-start',
            '@media (max-width: 1023px)': {
              width: '100%',
              position: 'static',
            },
          }}
        >
          <EndpointSummary />
        </div>
      </div>

      <EndpointFormActions
        mode={mode}
        isSubmitting={isSubmitting}
        hasChanges={hasChanges}
        codingAgent={codingAgent}
        onSubmit={onSubmit}
        onCancel={onCancel}
        componentId={componentId}
        embedded={embedded}
      />
    </>
  );
};

/** Helper component to display model metadata in the summary */
const ModelSummary = ({ model, modelName }: { model: ProviderModel | undefined; modelName: string }) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();

  const capabilities = getModelCapabilities(model);

  const contextWindow = formatTokens(model?.max_input_tokens);
  const inputCost = formatCost(model?.input_cost_per_token);
  const outputCost = formatCost(model?.output_cost_per_token);

  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs, minWidth: 0, maxWidth: '100%' }}>
      {/* Model name */}
      <Typography.Text
        bold
        css={{
          fontSize: theme.typography.fontSizeSm,
          wordBreak: 'break-all',
          overflowWrap: 'anywhere',
        }}
      >
        {modelName}
      </Typography.Text>

      {/* Capabilities */}
      {capabilities.length > 0 && (
        <Typography.Text
          color="secondary"
          css={{ fontSize: theme.typography.fontSizeSm, marginLeft: theme.spacing.sm }}
        >
          {capabilities.join(', ')}
        </Typography.Text>
      )}

      {/* Context & Cost info */}
      {model && (contextWindow || inputCost || outputCost) && (
        <div
          css={{
            display: 'flex',
            flexDirection: 'column',
            gap: 2,
            marginLeft: theme.spacing.sm,
            fontSize: theme.typography.fontSizeSm,
            color: theme.colors.textSecondary,
          }}
        >
          {contextWindow && (
            <span>
              {intl.formatMessage(
                { defaultMessage: 'Max input: {tokens}', description: 'Max input tokens' },
                { tokens: contextWindow },
              )}
            </span>
          )}
          {(inputCost || outputCost) && (
            <span>
              {intl.formatMessage(
                { defaultMessage: 'Cost: {input} in / {output} out', description: 'Model cost per token' },
                { input: inputCost ?? '-', output: outputCost ?? '-' },
              )}
            </span>
          )}
        </div>
      )}
    </div>
  );
};

/** Helper component to display API key info in the summary */
const ApiKeySummary = ({
  secretMode,
  newSecretName,
  existingSecretId,
  existingSecrets,
}: {
  secretMode: SecretMode;
  newSecretName?: string;
  existingSecretId?: string;
  existingSecrets?: SecretInfo[];
}) => {
  const apiKeyName =
    secretMode === 'new' ? newSecretName : existingSecrets?.find((s) => s.secret_id === existingSecretId)?.secret_name;

  if (!apiKeyName) {
    return (
      <Typography.Text color="secondary">
        <FormattedMessage defaultMessage="Not configured" description="Summary not configured" />
      </Typography.Text>
    );
  }

  return <Typography.Text>{apiKeyName}</Typography.Text>;
};

function EndpointApiKeyConfigurator({ componentId }: { componentId: string }) {
  const form = useFormContext<EndpointFormData>();
  const provider = useWatch({ control: form.control, name: 'provider' });
  const secretMode = useWatch({ control: form.control, name: 'secretMode' });
  const existingSecretId = useWatch({ control: form.control, name: 'existingSecretId' });
  const newSecret = useWatch({ control: form.control, name: 'newSecret' });

  const { existingSecrets, isLoadingSecrets, authModes, defaultAuthMode, isLoadingProviderConfig } =
    useApiKeyConfiguration({ provider });

  const apiKeyConfig: ApiKeyConfiguration = useMemo(
    () => ({
      mode: secretMode,
      existingSecretId: existingSecretId,
      newSecret: newSecret,
    }),
    [secretMode, existingSecretId, newSecret],
  );

  const handleApiKeyChange = useCallback(
    (config: ApiKeyConfiguration) => {
      if (config.mode !== secretMode) {
        form.setValue('secretMode', config.mode);
      }
      if (config.existingSecretId !== existingSecretId) {
        form.setValue('existingSecretId', config.existingSecretId);
      }
      if (config.newSecret !== newSecret) {
        form.setValue('newSecret', config.newSecret);
      }
    },
    [form, secretMode, existingSecretId, newSecret],
  );

  return (
    <ApiKeyConfigurator
      value={apiKeyConfig}
      onChange={handleApiKeyChange}
      provider={provider}
      existingSecrets={existingSecrets}
      isLoadingSecrets={isLoadingSecrets}
      authModes={authModes}
      defaultAuthMode={defaultAuthMode}
      isLoadingProviderConfig={isLoadingProviderConfig}
      componentId={`${componentId}.api-key`}
    />
  );
}

function EndpointSummary() {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const { control } = useFormContext<EndpointFormData>();
  const [provider, modelName, secretMode, existingSecretId, newSecretName, rateLimits] = useWatch({
    control,
    name: ['provider', 'modelName', 'secretMode', 'existingSecretId', 'newSecret.name', 'rateLimits'],
  });
  const { data: models } = useModelsQuery({ provider: provider || undefined });
  const selectedModel = models?.find((model) => model.model === modelName);
  const { existingSecrets } = useApiKeyConfiguration({ provider });
  return (
    <LongFormSummary
      title={intl.formatMessage({
        defaultMessage: 'Summary',
        description: 'Summary sidebar title',
      })}
    >
      <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.md }}>
        {/* Provider */}
        <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
          <Typography.Text bold color="secondary">
            <FormattedMessage defaultMessage="Provider" description="Summary provider label" />
          </Typography.Text>
          {provider ? (
            <Typography.Text>{formatProviderName(provider)}</Typography.Text>
          ) : (
            <Typography.Text color="secondary">
              <FormattedMessage defaultMessage="Not configured" description="Summary not configured" />
            </Typography.Text>
          )}
        </div>

        {/* Model */}
        <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
          <Typography.Text bold color="secondary">
            <FormattedMessage defaultMessage="Model" description="Summary model label" />
          </Typography.Text>
          {modelName ? (
            <ModelSummary model={selectedModel} modelName={modelName} />
          ) : (
            <Typography.Text color="secondary">
              <FormattedMessage defaultMessage="Not configured" description="Summary not configured" />
            </Typography.Text>
          )}
        </div>

        {/* API Key */}
        <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
          <Typography.Text bold color="secondary">
            <FormattedMessage defaultMessage="API Key" description="Summary API key label" />
          </Typography.Text>
          <ApiKeySummary
            secretMode={secretMode}
            newSecretName={newSecretName}
            existingSecretId={existingSecretId}
            existingSecrets={existingSecrets}
          />
        </div>

        {/* Rate Limits */}
        {rateLimits && rateLimits.length > 0 && (
          <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
            <Typography.Text bold color="secondary">
              <FormattedMessage defaultMessage="Rate limits" description="Summary rate limits label" />
            </Typography.Text>
            {rateLimits.map((limit, idx) => (
              <Typography.Text key={idx} css={{ fontSize: theme.typography.fontSizeSm }}>
                {intl.formatMessage(
                  {
                    defaultMessage: '{requests} / {period} ({scope})',
                    description: 'Summary row describing a configured rate limit rule',
                  },
                  {
                    requests: limit.requests || '-',
                    period:
                      limit.renewal_period === 'MINUTE'
                        ? intl.formatMessage({ defaultMessage: 'min', description: 'Short label for minute' })
                        : intl.formatMessage({ defaultMessage: 'hr', description: 'Short label for hour' }),
                    scope:
                      limit.key === 'SERVICE'
                        ? intl.formatMessage({
                            defaultMessage: 'All callers',
                            description: 'Summary label for SERVICE scope',
                          })
                        : intl.formatMessage({
                            defaultMessage: 'Per caller',
                            description: 'Summary label for USER_DEFAULT scope',
                          }),
                  },
                )}
              </Typography.Text>
            ))}
          </div>
        )}
      </div>
    </LongFormSummary>
  );
}

function EndpointFormActions({
  mode,
  isSubmitting,
  hasChanges,
  codingAgent,
  onSubmit,
  onCancel,
  componentId,
  embedded,
}: Pick<
  EndpointFormRendererProps,
  'mode' | 'isSubmitting' | 'hasChanges' | 'codingAgent' | 'onSubmit' | 'onCancel' | 'embedded'
> & { componentId: string }) {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const form = useFormContext<EndpointFormData>();
  const isFormComplete = useCreateEndpointFormComplete(form.control, codingAgent);
  const isButtonDisabled = mode === 'edit' ? !isFormComplete || !hasChanges : !isFormComplete;
  const buttonTooltip = !isFormComplete
    ? intl.formatMessage({
        defaultMessage: 'Please complete all required fields',
        description: 'Tooltip shown when submit button is disabled due to incomplete form',
      })
    : mode === 'edit' && !hasChanges
      ? intl.formatMessage({
          defaultMessage: 'No changes to save',
          description: 'Tooltip shown when save button is disabled due to no changes',
        })
      : undefined;

  return (
    <AssistantAwareActionBar
      css={{
        display: 'flex',
        justifyContent: 'flex-end',
        gap: theme.spacing.sm,
        padding: embedded ? `${theme.spacing.md}px 0 0 0` : theme.spacing.md,
        borderTop: `1px solid ${theme.colors.border}`,
        flexShrink: 0,
      }}
    >
      <Button componentId={`${componentId}.cancel`} onClick={onCancel}>
        <FormattedMessage defaultMessage="Cancel" description="Cancel button" />
      </Button>
      <Tooltip componentId={`${componentId}.submit-tooltip`} content={buttonTooltip}>
        <Button
          componentId={`${componentId}.submit`}
          type="primary"
          onClick={form.handleSubmit(onSubmit)}
          loading={isSubmitting}
          disabled={isButtonDisabled}
        >
          {mode === 'create' ? (
            <FormattedMessage defaultMessage="Create" description="Create button" />
          ) : (
            <FormattedMessage defaultMessage="Save changes" description="Save changes button" />
          )}
        </Button>
      </Tooltip>
    </AssistantAwareActionBar>
  );
}
