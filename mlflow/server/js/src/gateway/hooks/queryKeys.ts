export const GatewayQueryKeys = {
  secretsConfig: ['gateway_secrets_config'] as const,
  endpoints: ['gateway_endpoints'] as const,
  /** Prefix of every single-endpoint query */
  endpointDetails: ['gateway_endpoint'] as const,
  endpoint: (endpointId: string) => [...GatewayQueryKeys.endpointDetails, endpointId] as const,
  /** Mutation key of tracing-mode updates, so they can be tracked per endpoint */
  endpointTracingModeUpdate: (endpointId: string) => ['gateway_endpoint_tracing_mode', endpointId] as const,
  bindings: ['gateway_bindings'] as const,
  secrets: ['gateway_secrets'] as const,
  modelDefinitions: ['gateway_model_definitions'] as const,
  providers: ['gateway_providers'] as const,
  budgetPolicies: ['gateway_budget_policies'] as const,
  budgetWindows: ['gateway_budget_windows'] as const,
  guardrails: ['gateway_guardrails'] as const,
};
