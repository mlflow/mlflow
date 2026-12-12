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

jest.mock('./useCreateEndpointMutation');
jest.mock('./useCreateSecret');
jest.mock('./useCreateModelDefinitionMutation');
jest.mock('./useSetEndpointTagMutation');
jest.mock('./useEndpointsQuery');
jest.mock('./useProviderConfigQuery');
jest.mock('./useSecretsQuery');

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

  test('validates rate limits and includes rate_limit_config on submit when configured', async () => {
    const createModelDef = jest.fn().mockResolvedValue({
      model_definition: { model_definition_id: 'md-1' },
    } as never);
    const createEndpoint = jest.fn().mockResolvedValue({
      endpoint: { endpoint_id: 'ep-1', name: 'my-ep' },
    } as never);
    jest.mocked(useCreateModelDefinitionMutation).mockReturnValue({
      mutateAsync: createModelDef,
      error: null,
      isLoading: false,
      reset: jest.fn(),
    } as any);
    jest.mocked(useCreateEndpointMutation).mockReturnValue({
      mutateAsync: createEndpoint,
      error: null,
      isLoading: false,
      reset: jest.fn(),
    } as any);

    const { result } = renderHook(() => {
      const state = useCreateEndpointForm({ defaultProvider: 'openai', defaultModel: 'gpt-4o' });
      return { ...state, complete: useCreateEndpointFormComplete(state.form.control) };
    });

    act(() => {
      result.current.form.setValue('name', 'my-ep');
      result.current.form.setValue('secretMode', 'existing');
      result.current.form.setValue('existingSecretId', 'sec-1');
      result.current.form.setValue('rateLimits', [
        { key: 'SERVICE', requests: '60', renewal_period: 'MINUTE' },
        { key: 'SERVICE', requests: '120', renewal_period: 'MINUTE' },
      ]);
    });
    expect(result.current.complete).toBe(false);

    act(() => {
      result.current.form.setValue('rateLimits', [
        { key: 'SERVICE', requests: '60', renewal_period: 'MINUTE' },
        { key: 'USER_DEFAULT', requests: '0', renewal_period: 'HOUR' },
      ]);
    });
    expect(result.current.complete).toBe(true);

    await act(async () => {
      await result.current.handleSubmit(result.current.form.getValues());
    });

    expect(createEndpoint).toHaveBeenCalledWith(
      expect.objectContaining({
        name: 'my-ep',
        rate_limit_config: {
          rate_limits: [
            { key: 'SERVICE', requests: 60, renewal_period: 'MINUTE' },
            { key: 'USER_DEFAULT', requests: 0, renewal_period: 'HOUR' },
          ],
        },
      }),
    );
  });
});
