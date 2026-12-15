import { describe, jest, beforeEach, test, expect } from '@jest/globals';
import { renderHook, act, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '../../common/utils/reactQueryHooks';
import { useEditEndpointForm, type TrafficSplitModel } from './useEditEndpointForm';
import { useEndpointQuery } from './useEndpointQuery';
import { useEndpointsQuery } from './useEndpointsQuery';
import { useUpdateEndpointMutation } from './useUpdateEndpointMutation';
import { useCreateModelDefinitionMutation } from './useCreateModelDefinitionMutation';
import { useUpdateModelDefinitionMutation } from './useUpdateModelDefinitionMutation';
import { useCreateSecret } from './useCreateSecret';
import { GatewayApi } from '../api';
import type { ProviderConfig } from '../types';

jest.mock('../../common/utils/RoutingUtils', () => ({ useNavigate: () => jest.fn() }));
jest.mock('./useEndpointsQuery');
jest.mock('./useEndpointQuery');
jest.mock('./useUpdateEndpointMutation');
jest.mock('./useCreateModelDefinitionMutation');
jest.mock('./useUpdateModelDefinitionMutation');
jest.mock('./useCreateSecret');

const mockMutation = () => ({ mutateAsync: jest.fn(), error: null, isLoading: false, reset: jest.fn() }) as any;
const providerConfigs = {
  openai: {
    default_mode: 'api_key',
    auth_modes: [
      {
        mode: 'api_key',
        display_name: 'API Key',
        secret_fields: [{ name: 'api_key', type: 'string', required: true }],
        config_fields: [],
      },
    ],
  },
  bedrock: {
    default_mode: 'api_key',
    auth_modes: [
      { mode: 'default_chain', display_name: 'Default Credential Chain', secret_fields: [], config_fields: [] },
      {
        mode: 'iam_role',
        display_name: 'IAM Role Assumption',
        secret_fields: [],
        config_fields: [{ name: 'aws_role_name', type: 'string', required: true }],
      },
      {
        mode: 'access_keys',
        display_name: 'Access Keys',
        secret_fields: [
          { name: 'aws_access_key_id', type: 'string', required: true },
          { name: 'aws_secret_access_key', type: 'string', required: true },
        ],
        config_fields: [],
      },
    ],
  },
  vertex_ai: {
    default_mode: 'default_chain',
    auth_modes: [
      {
        mode: 'default_chain',
        display_name: 'Application Default Credentials',
        secret_fields: [],
        config_fields: [{ name: 'vertex_project', type: 'string', required: true }],
      },
    ],
  },
} satisfies Record<string, ProviderConfig>;

const buildModel = (apiKey: string): TrafficSplitModel => ({
  clientId: 'model-1',
  modelDefinitionName: 'model-def',
  provider: 'openai',
  modelName: 'gpt-4o',
  secretMode: 'new',
  existingSecretId: '',
  newSecret: { name: 'my-key', authMode: 'api_key', secretFields: { api_key: apiKey }, configFields: {} },
  weight: 100,
});
const credentialFreeModel = (
  provider: string,
  authMode: string,
  configFields: Record<string, string> = {},
): TrafficSplitModel => ({
  ...buildModel(''),
  provider,
  newSecret: { name: 'ambient-connection', authMode, secretFields: {}, configFields },
});
const renderForm = () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return renderHook(() => useEditEndpointForm('ep-1'), {
    wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
  });
};

describe('useEditEndpointForm', () => {
  beforeEach(() => {
    jest.restoreAllMocks();
    jest.clearAllMocks();
    jest.spyOn(GatewayApi, 'getProviderConfig').mockImplementation(async (provider) => {
      const entry = Object.entries(providerConfigs).find(([name]) => name === provider);
      if (!entry) throw new Error(`Unexpected provider: ${provider}`);
      return entry[1];
    });
    jest.mocked(useEndpointsQuery).mockReturnValue({ data: [] } as any);
    jest.mocked(useEndpointQuery).mockReturnValue({ data: undefined, isLoading: false, error: null } as any);
    jest.mocked(useUpdateEndpointMutation).mockReturnValue(mockMutation());
    jest.mocked(useCreateModelDefinitionMutation).mockReturnValue(mockMutation());
    jest.mocked(useUpdateModelDefinitionMutation).mockReturnValue(mockMutation());
    jest.mocked(useCreateSecret).mockReturnValue(mockMutation());
  });

  test('isFormComplete is false when a new API key contains non-ASCII characters', async () => {
    const { result } = renderForm();
    act(() => result.current.form.setValue('trafficSplitModels', [buildModel('rkskek')]));
    await waitFor(() => expect(result.current.isFormComplete).toBe(true));
    act(() => result.current.form.setValue('trafficSplitModels.0.newSecret.secretFields.api_key', '가나다'));
    expect(result.current.isFormComplete).toBe(false);
    act(() => result.current.form.setValue('trafficSplitModels.0.newSecret.secretFields.api_key', 'rkskek'));
    expect(result.current.isFormComplete).toBe(true);
  });

  test('accepts the credential-free default chain in a primary model', async () => {
    const { result } = renderForm();
    act(() => result.current.form.setValue('trafficSplitModels', [credentialFreeModel('bedrock', 'default_chain')]));
    await waitFor(() => expect(result.current.isFormComplete).toBe(true));
  });

  test('requires every configuration field for credential-free primary and fallback models', async () => {
    const { result } = renderForm();
    act(() => {
      result.current.form.setValue('trafficSplitModels', [
        credentialFreeModel('bedrock', 'iam_role', { aws_role_name: 'test-role' }),
      ]);
      result.current.form.setValue('fallbackModels', [
        { ...credentialFreeModel('vertex_ai', 'default_chain', { vertex_project: 'test-project' }), fallbackOrder: 1 },
      ]);
    });
    await waitFor(() => expect(result.current.isFormComplete).toBe(true));
    act(() => result.current.form.setValue('fallbackModels.0.newSecret.configFields.vertex_project', ''));
    expect(result.current.isFormComplete).toBe(false);
    act(() => result.current.form.setValue('fallbackModels.0.newSecret.configFields.vertex_project', 'test-project'));
    expect(result.current.isFormComplete).toBe(true);
    act(() => result.current.form.setValue('trafficSplitModels.0.newSecret.configFields.aws_role_name', '   '));
    expect(result.current.isFormComplete).toBe(false);
  });

  test('requires all secret fields rather than any one value', async () => {
    const { result } = renderForm();
    const model = credentialFreeModel('bedrock', 'access_keys');
    model.newSecret.secretFields = {
      aws_access_key_id: 'synthetic-access-key',
      aws_secret_access_key: 'synthetic-secret',
    };
    act(() => result.current.form.setValue('trafficSplitModels', [model]));
    await waitFor(() => expect(result.current.isFormComplete).toBe(true));
    act(() => result.current.form.setValue('trafficSplitModels.0.newSecret.secretFields.aws_secret_access_key', ''));
    expect(result.current.isFormComplete).toBe(false);
  });

  test('waits for the selected provider schema and rejects unknown auth modes', async () => {
    let resolveConfig!: (config: ProviderConfig) => void;
    const pendingConfig = new Promise<ProviderConfig>((resolve) => {
      resolveConfig = resolve;
    });
    jest.mocked(GatewayApi.getProviderConfig).mockReturnValueOnce(pendingConfig);
    const { result } = renderForm();
    act(() => result.current.form.setValue('trafficSplitModels', [credentialFreeModel('bedrock', 'default_chain')]));
    expect(result.current.isFormComplete).toBe(false);
    await act(async () => resolveConfig(providerConfigs.bedrock));
    await waitFor(() => expect(result.current.isFormComplete).toBe(true));
    act(() => result.current.form.setValue('trafficSplitModels.0.newSecret.authMode', 'unknown'));
    expect(result.current.isFormComplete).toBe(false);
  });

  test('does not need a provider schema when reusing an existing connection', () => {
    const { result } = renderForm();
    act(() =>
      result.current.form.setValue('trafficSplitModels', [
        { ...buildModel(''), secretMode: 'existing', existingSecretId: 'existing-secret' },
      ]),
    );
    expect(result.current.isFormComplete).toBe(true);
    expect(GatewayApi.getProviderConfig).not.toHaveBeenCalled();
  });

  test('submits the selected auth mode with an empty secret value', async () => {
    jest.mocked(useEndpointQuery).mockReturnValue({
      data: { endpoint: { endpoint_id: 'ep-1', name: 'endpoint', model_mappings: [] } },
      isLoading: false,
      error: null,
    } as any);
    const createSecret = mockMutation();
    createSecret.mutateAsync.mockResolvedValue({ secret: { secret_id: 'new-secret' } });
    jest.mocked(useCreateSecret).mockReturnValue(createSecret);
    const createModel = mockMutation();
    createModel.mutateAsync.mockResolvedValue({ model_definition: { model_definition_id: 'new-model' } });
    jest.mocked(useCreateModelDefinitionMutation).mockReturnValue(createModel);
    const updateEndpoint = mockMutation();
    jest.mocked(useUpdateEndpointMutation).mockReturnValue(updateEndpoint);
    const { result } = renderForm();
    act(() =>
      result.current.form.setValue('trafficSplitModels', [
        credentialFreeModel('bedrock', 'iam_role', { aws_role_name: 'test-role' }),
      ]),
    );
    await act(async () => result.current.handleSubmit(result.current.form.getValues()));
    expect(createSecret.mutateAsync).toHaveBeenCalledWith({
      secret_name: 'ambient-connection',
      secret_value: {},
      provider: 'bedrock',
      auth_config: { aws_role_name: 'test-role', auth_mode: 'iam_role' },
    });
    expect(updateEndpoint.mutateAsync).toHaveBeenCalledWith(
      expect.objectContaining({
        endpointId: 'ep-1',
        model_configs: [{ model_definition_id: 'new-model', linkage_type: 'PRIMARY', weight: 1 }],
      }),
    );
  });
});
