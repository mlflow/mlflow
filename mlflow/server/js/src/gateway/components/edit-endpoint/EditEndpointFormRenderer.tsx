import { Link, useSearchParams } from '../../../common/utils/RoutingUtils';
import {
  Alert,
  Breadcrumb,
  Button,
  InfoTooltip,
  Spinner,
  Switch,
  Tabs,
  Tooltip,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import type { UseFormReturn } from 'react-hook-form';
import { Controller } from 'react-hook-form';
import { useMemo, useState } from 'react';
import GatewayRoutes from '../../routes';
import Routes from '../../../experiment-tracking/routes';
import { SETTINGS_SECTION_LLM_CONNECTIONS } from '../../../settings/settingsSectionConstants';
import { GatewayLabel } from '../../../common/components/GatewayNewTag';
import { AssistantAwareActionBar } from '../../../common/components/AssistantAwareActionBar';
import { LongFormSummary } from '../../../common/components/long-form/LongFormSummary';
import type { EditEndpointFormData } from '../../hooks/useEditEndpointForm';
import { TrafficSplitConfigurator } from './TrafficSplitConfigurator';
import { FallbackModelsConfigurator } from './FallbackModelsConfigurator';
import { RateLimitsConfigurator } from './RateLimitsConfigurator';
import { CodingAgentStarterCard, StarterCodeCard } from './StarterCodeCard';
import { CODING_AGENT_TAG_KEY, VALID_CODING_AGENTS } from '../../hooks/useCreateEndpointForm';
import type { CodingAgentType } from '../../types';
import { EditableEndpointName } from './EditableEndpointName';
import { GatewayUsageSection } from './GatewayUsageSection';
import { TryInPlaygroundButton } from './TryInPlaygroundButton';
import type { Endpoint, EndpointModelMapping } from '../../types';
import { hasMixedTypeSafeProviders } from '../../utils/gatewayUtils';
import { getGatewayFeatureFilterOption } from '../../utils/gatewayFeatures';
import { GuardrailsTabContent } from '../guardrails/GuardrailsTabContent';
import { TracesV3Logs } from '../../../experiment-tracking/components/experiment-page/components/traces-v3/TracesV3Logs';
import { MonitoringConfigProvider } from '../../../experiment-tracking/hooks/useMonitoringConfig';
import { useMonitoringFiltersTimeRange } from '../../../experiment-tracking/hooks/useMonitoringFilters';
import { TracesV3DateSelector } from '../../../experiment-tracking/components/experiment-page/components/traces-v3/TracesV3DateSelector';
import { ExperimentViewTracesStatusLabels } from '@databricks/web-shared/genai-traces-table';
import { MetricsFilter } from '../../../common/components/MetricsFilter';
import {
  translateToMetricsFilters,
  translateToTracesPageFilters,
  TRACE_STATE_VALUES,
  type MetricFilter,
  type MetricFilterColumnOption,
} from '../../../common/components/MetricsFilter.utils';

/**
 * Returns the provider string to pass to StarterCodeCard.
 * If all models share the same passthrough API (treating openai and azure as equivalent),
 * returns the first model's provider so the passthrough tab is shown.
 * Otherwise returns undefined so only the MLflow Chat Completions tab is shown.
 */
export const getStarterCodeProvider = (modelMappings: EndpointModelMapping[]): string | undefined => {
  const normalized = new Set(
    modelMappings.map((m) => {
      const p = m.model_definition?.provider;
      return p === 'azure' ? 'openai' : p;
    }),
  );
  return normalized.size <= 1 ? modelMappings[0]?.model_definition?.provider : undefined;
};

const LogsTabContent = ({ experimentId }: { experimentId: string }) => {
  const { theme } = useDesignSystemTheme();
  const timeRange = useMonitoringFiltersTimeRange();

  return (
    <>
      <div
        css={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          marginBottom: theme.spacing.sm,
        }}
      >
        <TracesV3DateSelector excludeOptions={['ALL']} />
        <Link
          componentId="mlflow.gateway.edit_endpoint.traces_link"
          to={`/experiments/${experimentId}/traces`}
          css={{
            color: theme.colors.actionPrimaryBackgroundDefault,
            textDecoration: 'none',
            '&:hover': { textDecoration: 'underline' },
          }}
        >
          <FormattedMessage
            defaultMessage="Open full trace viewer"
            description="Link to open the full trace viewer for the endpoint's experiment"
          />
        </Link>
      </div>
      <TracesV3Logs experimentIds={[experimentId]} disableActions timeRange={timeRange} />
    </>
  );
};

export interface EditEndpointFormRendererProps {
  form: UseFormReturn<EditEndpointFormData>;
  isLoadingEndpoint: boolean;
  isSubmitting: boolean;
  loadError: Error | null;
  mutationError: Error | null;
  errorMessage: string | null;
  endpoint: Endpoint | undefined;
  existingEndpoints: Endpoint[] | undefined;
  isFormComplete: boolean;
  hasChanges: boolean;
  onSubmit: (values: EditEndpointFormData) => Promise<void>;
  onCancel: () => void;
  onNameUpdate: (newName: string) => Promise<void>;
  onUsageTrackingUpdate: (enabled: boolean) => Promise<void>;
}

export const EditEndpointFormRenderer = ({
  form,
  isLoadingEndpoint,
  isSubmitting,
  loadError,
  mutationError,
  errorMessage,
  endpoint,
  existingEndpoints,
  isFormComplete,
  hasChanges,
  onSubmit,
  onCancel,
  onNameUpdate,
  onUsageTrackingUpdate,
}: EditEndpointFormRendererProps) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const [searchParams, setSearchParams] = useSearchParams();
  const VALID_TABS = ['overview', 'guardrails', 'usage', 'traces'] as const;
  const tabParam = searchParams.get('tab');
  // Support legacy ?tab=configuration URLs
  const normalizedTab = tabParam === 'configuration' ? 'overview' : tabParam;
  const activeTab = VALID_TABS.includes(normalizedTab as (typeof VALID_TABS)[number])
    ? (normalizedTab as string)
    : 'overview';

  const trafficSplitModels = form.watch('trafficSplitModels');
  const fallbackModels = form.watch('fallbackModels');
  const experimentId = form.watch('experimentId');

  // Don't disable tabs that were requested via URL query param
  const isGuardrailsTabDisabled = !experimentId && activeTab !== 'guardrails';
  const isUsageTabDisabled = !experimentId && activeTab !== 'usage';
  const isTracesTabDisabled = !experimentId && activeTab !== 'traces';

  // Kept as local component state (not URL-backed) to mirror the GatewayUsagePage
  // pattern: filters affect charts immediately and propagate to the Logs tab only
  // when the user clicks a chart-tooltip "View logs" link.
  const [metricFilters, setMetricFilters] = useState<MetricFilter[]>([]);

  const chartFilters = useMemo(() => translateToMetricsFilters(metricFilters), [metricFilters]);
  const tracesNavigationFilters = useMemo(() => translateToTracesPageFilters(metricFilters), [metricFilters]);

  const metricsFilterColumnOptions = useMemo<MetricFilterColumnOption[]>(
    () => [
      {
        value: 'state',
        label: intl.formatMessage({
          defaultMessage: 'State',
          description: 'Gateway endpoint usage > metrics filter > state column option label',
        }),
        valueOptions: TRACE_STATE_VALUES.map((value) => ({
          value,
          label: intl.formatMessage(ExperimentViewTracesStatusLabels[value]),
        })),
      },
      getGatewayFeatureFilterOption(intl),
    ],
    [intl],
  );

  const tooltipLinkUrlBuilder = useMemo(() => {
    if (!endpoint) return undefined;
    return (_experimentId: string, timestampMs: number, timeIntervalSeconds: number) =>
      GatewayRoutes.getEndpointDetailsRoute(endpoint.endpoint_id, {
        tab: 'traces',
        startTime: new Date(timestampMs).toISOString(),
        endTime: new Date(timestampMs + timeIntervalSeconds * 1000).toISOString(),
        filters: tracesNavigationFilters,
      });
  }, [endpoint, tracesNavigationFilters]);

  const totalWeight = trafficSplitModels.reduce((sum, m) => sum + m.weight, 0);
  const isValidTotal = Math.abs(totalWeight - 100) < 0.01;
  const providerCompatibilityError = hasMixedTypeSafeProviders([...trafficSplitModels, ...fallbackModels])
    ? intl.formatMessage({
        defaultMessage: 'TypeSafe endpoints require all primary and fallback models to use TypeSafe.',
        description: 'Validation error for mixing TypeSafe evaluation models with other providers',
      })
    : undefined;

  const uniqueSecretNames = useMemo(
    () => [
      ...new Set(endpoint?.model_mappings.map((m) => m.model_definition?.secret_name).filter(Boolean) as string[]),
    ],
    [endpoint?.model_mappings],
  );

  if (isLoadingEndpoint) {
    return (
      <div css={{ overflow: 'hidden', display: 'flex', flexDirection: 'column', flex: 1 }}>
        <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm, padding: theme.spacing.md }}>
          <Spinner size="small" />
          <FormattedMessage defaultMessage="Loading endpoint..." description="Loading message for endpoint" />
        </div>
      </div>
    );
  }

  if (loadError) {
    return (
      <div css={{ overflow: 'hidden', display: 'flex', flexDirection: 'column', flex: 1 }}>
        <div css={{ padding: theme.spacing.md }}>
          <Alert
            componentId="mlflow.gateway.edit-endpoint.error"
            type="error"
            message={loadError.message ?? 'Endpoint not found'}
          />
        </div>
      </div>
    );
  }

  return (
    <div css={{ overflow: 'hidden', display: 'flex', flexDirection: 'column', flex: 1 }}>
      <div css={{ padding: theme.spacing.md }}>
        <Breadcrumb includeTrailingCaret>
          <Breadcrumb.Item>
            <Link
              componentId="mlflow.gateway.edit_endpoint.breadcrumb_gateway_link"
              to={GatewayRoutes.gatewayPageRoute}
            >
              <GatewayLabel />
            </Link>
          </Breadcrumb.Item>
          <Breadcrumb.Item>
            <Link
              componentId="mlflow.gateway.edit_endpoint.breadcrumb_endpoints_link"
              to={GatewayRoutes.gatewayPageRoute}
            >
              <FormattedMessage defaultMessage="Endpoints" description="Breadcrumb link to endpoints list" />
            </Link>
          </Breadcrumb.Item>
        </Breadcrumb>
        <div
          css={{
            marginTop: theme.spacing.sm,
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: theme.spacing.md,
          }}
        >
          <EditableEndpointName
            endpoint={endpoint}
            existingEndpoints={existingEndpoints}
            onNameUpdate={onNameUpdate}
            isSubmitting={isSubmitting}
          />
          {endpoint &&
            !endpoint.model_mappings.some(
              ({ model_definition }) =>
                model_definition?.provider === 'typesafe' ||
                (model_definition?.provider === 'openrouter' &&
                  /^~?typesafe\/jev-(?:latest|\d+(?:\.\d+)*)$/.test(model_definition.model_name)),
            ) && <TryInPlaygroundButton endpointName={endpoint.name} experimentId={experimentId} />}
        </div>
      </div>

      {mutationError && (
        <div css={{ padding: `0 ${theme.spacing.md}px` }}>
          <Alert
            componentId="mlflow.gateway.edit-endpoint.mutation-error"
            closable={false}
            message={errorMessage}
            type="error"
            css={{ marginBottom: theme.spacing.md }}
          />
        </div>
      )}

      <Tabs.Root
        componentId="mlflow.gateway.endpoint.tabs"
        valueHasNoPii
        value={activeTab}
        onValueChange={(value) => {
          setSearchParams(
            (params) => {
              params.set('tab', value);
              return params;
            },
            { replace: true },
          );
        }}
        css={{ flex: 1, display: 'flex', flexDirection: 'column', minHeight: 0 }}
      >
        <div css={{ paddingLeft: theme.spacing.md, paddingRight: theme.spacing.md }}>
          <Tabs.List>
            <Tabs.Trigger value="overview">
              <FormattedMessage defaultMessage="Overview" description="Tab label for endpoint overview" />
            </Tabs.Trigger>
            {isGuardrailsTabDisabled ? (
              <Tooltip
                componentId="mlflow.gateway.endpoint.guardrails-tab-tooltip"
                content={intl.formatMessage({
                  defaultMessage: 'Enable Usage Tracking in the Overview tab to configure guardrails',
                  description:
                    'Tooltip shown on disabled Guardrails tab explaining that usage tracking must be enabled first',
                })}
              >
                <Tabs.Trigger value="guardrails" disabled>
                  <FormattedMessage defaultMessage="Guardrails" description="Tab label for endpoint guardrails" />
                </Tabs.Trigger>
              </Tooltip>
            ) : (
              <Tabs.Trigger value="guardrails">
                <FormattedMessage defaultMessage="Guardrails" description="Tab label for endpoint guardrails" />
              </Tabs.Trigger>
            )}
            {isUsageTabDisabled ? (
              <Tooltip
                componentId="mlflow.gateway.endpoint.usage-tab-tooltip"
                content={intl.formatMessage({
                  defaultMessage: 'Enable Usage Tracking in the Overview tab to view usage metrics',
                  description:
                    'Tooltip shown on disabled Usage tab explaining that usage tracking must be enabled first',
                })}
              >
                <Tabs.Trigger value="usage" disabled>
                  <FormattedMessage defaultMessage="Usage" description="Tab label for endpoint usage metrics" />
                </Tabs.Trigger>
              </Tooltip>
            ) : (
              <Tabs.Trigger value="usage">
                <FormattedMessage defaultMessage="Usage" description="Tab label for endpoint usage metrics" />
              </Tabs.Trigger>
            )}
            {isTracesTabDisabled ? (
              <Tooltip
                componentId="mlflow.gateway.endpoint.traces-tab-tooltip"
                content={intl.formatMessage({
                  defaultMessage: 'Enable Usage Tracking in the Overview tab to view logs',
                  description:
                    'Tooltip shown on disabled Logs tab explaining that usage tracking must be enabled first',
                })}
              >
                <Tabs.Trigger value="traces" disabled>
                  <FormattedMessage defaultMessage="Logs" description="Tab label for endpoint logs" />
                </Tabs.Trigger>
              </Tooltip>
            ) : (
              <Tabs.Trigger value="traces">
                <FormattedMessage defaultMessage="Logs" description="Tab label for endpoint logs" />
              </Tabs.Trigger>
            )}
          </Tabs.List>
        </div>

        <div
          css={{
            flex: 1,
            display: 'flex',
            gap: theme.spacing.md,
            padding: `${theme.spacing.md}px`,
            overflow: 'auto',
            backgroundColor: theme.colors.backgroundPrimary,
          }}
        >
          <div css={{ flex: 1 }}>
            <Tabs.Content value="overview">
              <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.lg }}>
                {(() => {
                  const rawAgent = endpoint?.tags?.find((t) => t.key === CODING_AGENT_TAG_KEY)?.value;
                  const codingAgent = VALID_CODING_AGENTS.includes(rawAgent as CodingAgentType)
                    ? (rawAgent as CodingAgentType)
                    : undefined;
                  return (
                    <>
                      {/* Unified Model card — hidden for coding-agent endpoints */}
                      {!codingAgent && (
                        <div
                          css={{
                            padding: theme.spacing.md,
                            border: `1px solid ${theme.colors.border}`,
                            borderRadius: theme.borders.borderRadiusMd,
                            backgroundColor: theme.colors.backgroundSecondary,
                          }}
                        >
                          <Typography.Title level={3} css={{ margin: 0 }}>
                            <FormattedMessage
                              defaultMessage="Model"
                              description="Gateway > Endpoint details > Section title for model configuration card"
                            />
                          </Typography.Title>

                          {/* Primary sub-section */}
                          <div
                            css={{
                              marginTop: theme.spacing.md,
                              padding: theme.spacing.md,
                              border: `1px solid ${theme.colors.border}`,
                              borderRadius: theme.borders.borderRadiusMd,
                              backgroundColor: theme.colors.backgroundPrimary,
                            }}
                          >
                            <Typography.Title level={4} css={{ margin: 0 }}>
                              <FormattedMessage
                                defaultMessage="Primary Model"
                                description="Gateway > Endpoint details > Sub-section title for primary traffic split models"
                              />
                            </Typography.Title>

                            <div css={{ marginTop: theme.spacing.md }}>
                              <Controller
                                control={form.control}
                                name="trafficSplitModels"
                                render={({ field }) => (
                                  <TrafficSplitConfigurator
                                    value={field.value}
                                    onChange={field.onChange}
                                    componentId="mlflow.gateway.edit-endpoint.traffic-split"
                                  />
                                )}
                              />
                            </div>
                          </div>

                          <Controller
                            control={form.control}
                            name="fallbackModels"
                            render={({ field }) => (
                              <FallbackModelsConfigurator
                                value={field.value}
                                onChange={field.onChange}
                                componentId="mlflow.gateway.edit-endpoint.fallback"
                              />
                            )}
                          />
                          {providerCompatibilityError && (
                            <Alert
                              componentId="mlflow.gateway.edit-endpoint.provider-compatibility-error"
                              type="error"
                              closable={false}
                              message={providerCompatibilityError}
                              css={{ marginTop: theme.spacing.md }}
                            />
                          )}
                        </div>
                      )}

                      {/* Rate Limits card */}
                      <div
                        css={{
                          padding: theme.spacing.md,
                          border: `1px solid ${theme.colors.border}`,
                          borderRadius: theme.borders.borderRadiusMd,
                          backgroundColor: theme.colors.backgroundSecondary,
                        }}
                      >
                        <Typography.Title level={3} css={{ margin: 0 }}>
                          <FormattedMessage
                            defaultMessage="Rate Limits"
                            description="Gateway > Endpoint details > Section title for rate limits configuration card"
                          />
                        </Typography.Title>
                        <div css={{ marginTop: theme.spacing.md }}>
                          <Controller
                            control={form.control}
                            name="rateLimits"
                            render={({ field }) => (
                              <RateLimitsConfigurator
                                value={field.value ?? []}
                                onChange={field.onChange}
                                componentId="mlflow.gateway.edit-endpoint.rate-limits"
                                disabled={isSubmitting}
                              />
                            )}
                          />
                        </div>
                      </div>

                      {endpoint &&
                        (codingAgent ? (
                          <CodingAgentStarterCard endpointName={endpoint.name} codingAgent={codingAgent} />
                        ) : (
                          <StarterCodeCard
                            endpointName={endpoint.name}
                            provider={getStarterCodeProvider(endpoint.model_mappings)}
                          />
                        ))}
                    </>
                  );
                })()}
              </div>
            </Tabs.Content>

            <Tabs.Content value="guardrails">
              {endpoint && (
                <GuardrailsTabContent
                  endpointName={endpoint.name}
                  endpointId={endpoint.endpoint_id}
                  experimentId={experimentId}
                />
              )}
            </Tabs.Content>

            <Tabs.Content value="usage">
              {experimentId && (
                <GatewayUsageSection
                  experimentId={experimentId}
                  tooltipLinkUrlBuilder={tooltipLinkUrlBuilder}
                  additionalControls={
                    <MetricsFilter
                      filters={metricFilters}
                      setFilters={setMetricFilters}
                      columnOptions={metricsFilterColumnOptions}
                    />
                  }
                  filters={chartFilters}
                />
              )}
            </Tabs.Content>

            <Tabs.Content value="traces" css={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
              {experimentId && (
                <MonitoringConfigProvider>
                  <LogsTabContent experimentId={experimentId} />
                </MonitoringConfigProvider>
              )}
            </Tabs.Content>
          </div>

          {activeTab === 'overview' && endpoint && (
            <div
              css={{
                width: 280,
                flexShrink: 0,
                position: 'sticky',
                top: 0,
                alignSelf: 'flex-start',
              }}
            >
              <LongFormSummary
                title={intl.formatMessage({
                  defaultMessage: 'Gateway Endpoint Details',
                  description: 'Sidebar title for endpoint details panel',
                })}
              >
                <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.md }}>
                  <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
                    <Typography.Text bold color="secondary" css={{ fontSize: theme.typography.fontSizeSm }}>
                      <FormattedMessage defaultMessage="Date created" description="Label for endpoint creation date" />
                    </Typography.Text>
                    <Typography.Text css={{ fontSize: theme.typography.fontSizeSm }}>
                      {intl.formatDate(new Date(endpoint.created_at), {
                        year: 'numeric',
                        month: 'short',
                        day: 'numeric',
                        hour: '2-digit',
                        minute: '2-digit',
                        timeZoneName: 'short',
                      })}
                    </Typography.Text>
                  </div>

                  {uniqueSecretNames.length > 0 && (
                    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
                      <Typography.Text bold color="secondary" css={{ fontSize: theme.typography.fontSizeSm }}>
                        <FormattedMessage
                          defaultMessage="{count, plural, =1 {API key} other {API keys}}"
                          description="Label for endpoint API key(s)"
                          values={{ count: uniqueSecretNames.length }}
                        />
                      </Typography.Text>
                      {uniqueSecretNames.map((secretName) => (
                        <Link
                          key={secretName}
                          componentId="mlflow.gateway.edit-endpoint.api-key-link"
                          to={Routes.getSettingsSectionRoute(SETTINGS_SECTION_LLM_CONNECTIONS)}
                          css={{
                            fontSize: theme.typography.fontSizeSm,
                            color: theme.colors.actionPrimaryBackgroundDefault,
                            textDecoration: 'none',
                            '&:hover': { textDecoration: 'underline' },
                          }}
                        >
                          {secretName}
                        </Link>
                      ))}
                    </div>
                  )}

                  <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
                    <Typography.Text bold color="secondary" css={{ fontSize: theme.typography.fontSizeSm }}>
                      <FormattedMessage
                        defaultMessage="Rate limits"
                        description="Label for configured rate limits in endpoint details sidebar"
                      />
                    </Typography.Text>
                    {endpoint.rate_limit_config?.rate_limits?.length ? (
                      endpoint.rate_limit_config.rate_limits.map((limit) => (
                        <Typography.Text
                          key={`${limit.key}-${limit.renewal_period}`}
                          css={{ fontSize: theme.typography.fontSizeSm }}
                        >
                          {intl.formatMessage(
                            {
                              defaultMessage: '{requests} / {period} ({scope})',
                              description: 'Sidebar summary row for an endpoint rate limit',
                            },
                            {
                              requests: limit.requests,
                              period:
                                limit.renewal_period === 'MINUTE'
                                  ? intl.formatMessage({ defaultMessage: 'min', description: 'Short label for minute' })
                                  : intl.formatMessage({ defaultMessage: 'hr', description: 'Short label for hour' }),
                              scope:
                                limit.key === 'SERVICE'
                                  ? intl.formatMessage({
                                      defaultMessage: 'All callers',
                                      description: 'Sidebar label for SERVICE rate limit scope',
                                    })
                                  : intl.formatMessage({
                                      defaultMessage: 'Per caller',
                                      description: 'Sidebar label for USER_DEFAULT rate limit scope',
                                    }),
                            },
                          )}
                        </Typography.Text>
                      ))
                    ) : (
                      <Typography.Text color="secondary" css={{ fontSize: theme.typography.fontSizeSm }}>
                        <FormattedMessage
                          defaultMessage="Unlimited"
                          description="Label shown in endpoint details sidebar when no rate limits are configured"
                        />
                      </Typography.Text>
                    )}
                  </div>

                  <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
                    <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.xs }}>
                      <Typography.Text bold color="secondary" css={{ fontSize: theme.typography.fontSizeSm }}>
                        <FormattedMessage
                          defaultMessage="Usage tracking"
                          description="Label for usage tracking toggle in sidebar"
                        />
                      </Typography.Text>
                      <InfoTooltip
                        componentId="mlflow.gateway.edit-endpoint.usage-tracking-info"
                        content={intl.formatMessage({
                          defaultMessage:
                            'When enabled, all requests to this endpoint will be logged as traces. This allows you to monitor usage, debug issues, and analyze performance.',
                          description: 'Tooltip explaining what usage tracking does',
                        })}
                      />
                    </div>
                    <Controller
                      control={form.control}
                      name="usageTracking"
                      render={({ field }) => (
                        <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm }}>
                          <Switch
                            componentId="mlflow.gateway.edit-endpoint.usage-tracking.toggle"
                            checked={field.value}
                            onChange={(checked) => void onUsageTrackingUpdate(checked)}
                            disabled={isSubmitting}
                            aria-label="Enable usage tracking"
                          />
                          <Typography.Text css={{ fontSize: theme.typography.fontSizeSm }}>
                            {field.value ? (
                              <FormattedMessage defaultMessage="On" description="Usage tracking enabled state" />
                            ) : (
                              <FormattedMessage defaultMessage="Off" description="Usage tracking disabled state" />
                            )}
                          </Typography.Text>
                        </div>
                      )}
                    />
                  </div>
                </div>
              </LongFormSummary>
            </div>
          )}
        </div>
      </Tabs.Root>

      {hasChanges && activeTab === 'overview' && (
        <AssistantAwareActionBar
          css={{
            display: 'flex',
            justifyContent: 'flex-end',
            gap: theme.spacing.sm,
            padding: theme.spacing.md,
            borderTop: `1px solid ${theme.colors.border}`,
            flexShrink: 0,
          }}
        >
          <Button componentId="mlflow.gateway.edit-endpoint.cancel" onClick={onCancel}>
            <FormattedMessage defaultMessage="Cancel" description="Cancel button" />
          </Button>
          <Tooltip
            componentId="mlflow.gateway.edit-endpoint.save-tooltip"
            content={
              providerCompatibilityError ??
              (!isFormComplete && trafficSplitModels.length > 0 && !isValidTotal
                ? intl.formatMessage({
                    defaultMessage: 'Traffic split percentages must total 100%',
                    description: 'Tooltip shown when save button is disabled due to invalid traffic split total',
                  })
                : !isFormComplete
                  ? intl.formatMessage({
                      defaultMessage: 'Please configure at least one model in traffic split',
                      description: 'Tooltip shown when save button is disabled due to incomplete form',
                    })
                  : undefined)
            }
          >
            <Button
              componentId="mlflow.gateway.edit-endpoint.save"
              type="primary"
              onClick={form.handleSubmit(onSubmit)}
              loading={isSubmitting}
              disabled={!isFormComplete || Boolean(providerCompatibilityError)}
            >
              <FormattedMessage defaultMessage="Save changes" description="Save changes button" />
            </Button>
          </Tooltip>
        </AssistantAwareActionBar>
      )}
    </div>
  );
};
