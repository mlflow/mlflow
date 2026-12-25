import { describe, jest, beforeEach, test, expect } from '@jest/globals';
import { renderHook, act } from '@testing-library/react';
import { useCreateEndpointForm, useCreateEndpointFormComplete } from './useCreateEndpointForm';
import { useCreateEndpointMutation } from './useCreateEndpointMutation';
import { useCreateSecret } from './useCreateSecret';
import { useCreateModelDefinitionMutation } from './useCreateModelDefinitionMutation';
import { useSetEndpointTagMutation } from './useSetEndpointTagMutation';
import { useEndpointsQuery } from './useEndpointsQuery';
import { useProviderConfigQuery } from './useProviderConfigQuery';
import { useSecretsQuery } from './useSecretsQuery';
import { telemetryClient } from '../../telemetry/TelemetryClient';

jest.mock('./useCreateEndpointMutation');
jest.mock('./useCreateSecret');
jest.mock('./useCreateModelDefinitionMutation');
jest.mock('./useSetEndpointTagMutation');
jest.mock('./useEndpointsQuery');
jest.mock('./useProviderConfigQuery');
jest.mock('./useSecretsQuery');
jest.mock('../../telemetry/TelemetryClient', () => ({
  telemetryClient: { logEventWithMetadata_I_CONFIRM_THERE_IS_NO_PII: jest.fn() },
}));

const mockMutation = () => ({ mutateAsync: jest.fn(), error: null, isLoading: false, reset: jest.fn() }) as any;

describe('useCreateEndpointForm', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.mocked(useCreateEndpointMutation).mockReturnValue(mockMutation());
    jest.mocked(useCreateSecret).mockReturnValue(mockMutation());
    jest.mocked(useCreateModelDefinitionMutation).mockReturnValue(mockMutation());
    jest.mocked(useSetEndpointTagMutation).mockReturnValue(mockMutation());
    jest.mocked(useEndpointsQuery).mockReturnValue({ data: [] } as any);
    jest.mocked(useSecretsQuery).mockReturnValue({ data: [] } as any);
    jest.mocked(useProviderConfigQuery).mockReturnValue({
      data: {
        default_mode: 'api_key',
        auth_modes: [{ mode: 'api_key', secret_fields: [{ name: 'api_key', required: true }], config_fields: [] }],
      },
    } as any);
  });

  test('isFormComplete is false when an API key contains non-ASCII characters', () => {
    const { result } = renderHook(() => {
      const state = useCreateEndpointForm({
        defaultProvider: 'openai',
        defaultModel: 'gpt-4o',
        defaultSecretName: 'my-key',
      });
      return { ...state, isFormComplete: useCreateEndpointFormComplete(state.form.control) };
    });

    act(() => {
      result.current.form.setValue('newSecret.authMode', 'api_key');
      result.current.form.setValue('newSecret.secretFields', { api_key: '가나다' });
    });
    expect(result.current.isFormComplete).toBe(false);

    act(() => {
      result.current.form.setValue('newSecret.secretFields', { api_key: 'rkskek' });
    });
    expect(result.current.isFormComplete).toBe(true);
  });

  test('defaults to full tracing', () => {
    const { result } = renderHook(() => useCreateEndpointForm({}));
    expect(result.current.form.getValues('tracingMode')).toBe('full');
  });

  test.each([
    ['off', false, false],
    ['metadata_only', true, true],
    ['full', true, false],
  ] as const)(
    'creates the endpoint with the flags for tracing mode %s',
    async (tracingMode, usageTracking, excludeContent) => {
      const createSecret = mockMutation();
      createSecret.mutateAsync.mockResolvedValue({ secret: { secret_id: 's-1' } });
      const createModelDefinition = mockMutation();
      createModelDefinition.mutateAsync.mockResolvedValue({ model_definition: { model_definition_id: 'md-1' } });
      const createEndpoint = mockMutation();
      createEndpoint.mutateAsync.mockResolvedValue({ endpoint: { endpoint_id: 'ep-1' } });
      jest.mocked(useCreateSecret).mockReturnValue(createSecret);
      jest.mocked(useCreateModelDefinitionMutation).mockReturnValue(createModelDefinition);
      jest.mocked(useCreateEndpointMutation).mockReturnValue(createEndpoint);
      const { result } = renderHook(() =>
        useCreateEndpointForm({ defaultProvider: 'openai', defaultModel: 'gpt-4o', defaultSecretName: 'my-key' }),
      );

      await act(() =>
        result.current.handleSubmit({ ...result.current.form.getValues(), name: 'my-endpoint', tracingMode }),
      );

      const payload = createEndpoint.mutateAsync.mock.calls[0][0];
      expect(payload.usage_tracking).toBe(usageTracking);
      // Only sent when redacting, so other modes work against stores without the parameter
      if (excludeContent) {
        expect(payload.exclude_content).toBe(true);
      } else {
        expect(payload).not.toHaveProperty('exclude_content');
      }
      expect(telemetryClient.logEventWithMetadata_I_CONFIRM_THERE_IS_NO_PII).toHaveBeenCalledWith(
        'mlflow.gateway.endpoint.create',
        'onSubmitSuccess',
        expect.objectContaining({ usageTracking: String(usageTracking), excludeContent: String(excludeContent) }),
      );
    },
  );
  test.each([false, undefined, true])('handles server redaction confirmation (%s)', async (excludeContent) => {
    const onSuccess = jest.fn();
    const endpoint = { endpoint_id: 'created-once', usage_tracking: true, exclude_content: excludeContent };
    const createModelDefinition = mockMutation();
    createModelDefinition.mutateAsync.mockResolvedValue({ model_definition: { model_definition_id: 'md-1' } });
    const createEndpoint = mockMutation();
    createEndpoint.mutateAsync.mockResolvedValue({ endpoint });
    jest.mocked(useCreateModelDefinitionMutation).mockReturnValue(createModelDefinition);
    jest.mocked(useCreateEndpointMutation).mockReturnValue(createEndpoint);
    const { result } = renderHook(() => useCreateEndpointForm({ onSuccess }));
    const values = {
      ...result.current.form.getValues(),
      name: 'created-once',
      provider: 'openai',
      modelName: 'gpt-4o',
      secretMode: 'existing' as const,
      existingSecretId: 's-1',
      tracingMode: 'metadata_only' as const,
    };

    await act(() => result.current.handleSubmit(values));

    if (excludeContent) {
      expect(result.current.error).toBeNull();
      expect(onSuccess).toHaveBeenCalledTimes(1);
      expect(onSuccess).toHaveBeenCalledWith(endpoint);
      expect(createEndpoint.mutateAsync).toHaveBeenCalledTimes(1);
      return;
    }
    expect(result.current.error?.message).toContain('did not enable message content redaction');
    expect(onSuccess).not.toHaveBeenCalled();
    await act(() => result.current.handleSubmit(values));
    expect(onSuccess).toHaveBeenCalledTimes(1);
    expect(onSuccess).toHaveBeenCalledWith(endpoint);
    expect(createEndpoint.mutateAsync).toHaveBeenCalledTimes(1);
    expect(createModelDefinition.mutateAsync).toHaveBeenCalledTimes(1);
    expect(jest.mocked(useCreateSecret)().mutateAsync).not.toHaveBeenCalled();
  });

  test('refreshes completeness when switching between new and existing credentials', () => {
    const { result } = renderHook(() => {
      const state = useCreateEndpointForm({ defaultProvider: 'openai', defaultModel: 'model-1' });
      return { ...state, complete: useCreateEndpointFormComplete(state.form.control) };
    });
    expect(result.current.complete).toBe(false);
    act(() => result.current.form.setValue('secretMode', 'existing'));
    expect(result.current.complete).toBe(false);
    act(() => result.current.form.setValue('existingSecretId', 'secret-1'));
    expect(result.current.complete).toBe(true);
    act(() => result.current.form.setValue('secretMode', 'new'));
    expect(result.current.complete).toBe(false);
    act(() =>
      result.current.form.setValue('newSecret', {
        name: 'key',
        authMode: 'api_key',
        secretFields: { api_key: 'synthetic' },
        configFields: {},
      }),
    );
    expect(result.current.complete).toBe(true);
    act(() => result.current.form.setValue('provider', 'anthropic'));
    expect(result.current.complete).toBe(false);
    expect(result.current.form.getValues()).toMatchObject({
      modelName: '',
      secretMode: 'new',
      existingSecretId: '',
      newSecret: { name: '', authMode: '', secretFields: {}, configFields: {} },
    });
  });

  test('updates coding-agent completeness when its name changes', () => {
    const { result } = renderHook(() => {
      const state = useCreateEndpointForm({ codingAgent: 'codex' });
      return { ...state, complete: useCreateEndpointFormComplete(state.form.control, 'codex') };
    });
    expect(result.current.complete).toBe(true);
    act(() => result.current.form.setValue('name', ''));
    expect(result.current.complete).toBe(false);
    act(() => result.current.form.setValue('name', 'corrected'));
    expect(result.current.complete).toBe(true);
  });
});
