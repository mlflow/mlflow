import type { Endpoint } from '../types';

export const GATEWAY_MODEL_PREFIX = 'gateway:/';
const DATABRICKS_MODEL_PREFIX = 'databricks:/';

export const hasMixedTypeSafeProviders = (models: { provider: string }[]): boolean =>
  models.some((model) => model.provider === 'typesafe') &&
  models.some((model) => model.provider && model.provider !== 'typesafe');

export enum ModelProvider {
  GATEWAY = 'gateway',
  DATABRICKS = 'databricks',
  OTHER = 'other',
}

export const getModelProvider = (model: string | undefined): ModelProvider => {
  if (!model || model.startsWith(GATEWAY_MODEL_PREFIX)) {
    return ModelProvider.GATEWAY;
  }
  return ModelProvider.OTHER;
};

export const getEndpointNameFromGatewayModel = (model: string | undefined): string | undefined => {
  if (model?.startsWith(GATEWAY_MODEL_PREFIX)) {
    return model.replace(GATEWAY_MODEL_PREFIX, '');
  }
  if (model?.startsWith(DATABRICKS_MODEL_PREFIX)) {
    return ModelProvider.DATABRICKS;
  }
  return undefined;
};

export const formatGatewayModelFromEndpoint = (endpointName: string): string => {
  return `${GATEWAY_MODEL_PREFIX}${endpointName}`;
};

export const getEndpointDisplayInfo = (
  endpoint: Endpoint,
): { id: string; provider: string; modelName: string } | undefined => {
  const firstMapping = endpoint.model_mappings?.[0];
  if (firstMapping?.model_definition) {
    return {
      id: firstMapping.endpoint_id,
      provider: firstMapping.model_definition.provider,
      modelName: firstMapping.model_definition.model_name,
    };
  }
  return undefined;
};

/**
 * Validates if an endpoint name is URL-safe.
 * Matches the backend validation pattern: ASCII alphanumeric, underscore, hyphen, and dot only.
 * This allows the name to be used directly in URL paths.
 *
 * @param name - The endpoint name to validate
 * @returns true if the name is valid for use in URLs
 */
export const isValidEndpointName = (name: string): boolean => {
  return /^[a-zA-Z0-9_\-.]+$/.test(name);
};

/**
 * Generates a unique copy name for an endpoint.
 * Produces names like "my-endpoint-copy-1", "my-endpoint-copy-2", etc.
 */
export const generateCopyName = (originalName: string, existingNames: string[]): string => {
  const nameSet = new Set(existingNames);
  let counter = 1;
  let candidate = `${originalName}-copy-${counter}`;
  while (nameSet.has(candidate)) {
    counter++;
    candidate = `${originalName}-copy-${counter}`;
  }
  return candidate;
};

/**
 * The three valid tracing states for an endpoint, combining the `usage_tracking`
 * and `exclude_content` flags ("exclude content without tracking" is meaningless):
 * - 'off': no traces are logged
 * - 'metadata_only': traces are logged without request/response content
 * - 'full': traces are logged with complete request/response content
 */
export const USAGE_TRACKING_MODES = ['off', 'metadata_only', 'full'] as const;
export type UsageTrackingMode = (typeof USAGE_TRACKING_MODES)[number];

export const CONTENT_REDACTION_NOT_CONFIRMED_MESSAGE =
  'The server did not enable message content redaction. Requests may log full content. Check server support before sending sensitive data.';

/** Inverse of {@link getEndpointUsageTrackingMode}: the endpoint flags to persist for a mode. */
export const getUsageTrackingFlags = (
  mode: UsageTrackingMode,
): { usageTracking: boolean; excludeContent: boolean } => ({
  usageTracking: mode !== 'off',
  excludeContent: mode === 'metadata_only',
});

/** The tracing mode an endpoint is stored with (missing flags read as off, as elsewhere in the UI). */
export const getEndpointUsageTrackingMode = ({
  usage_tracking,
  exclude_content,
}: Pick<Endpoint, 'usage_tracking' | 'exclude_content'>): UsageTrackingMode => {
  if (!usage_tracking) {
    return 'off';
  }
  return exclude_content ? 'metadata_only' : 'full';
};
