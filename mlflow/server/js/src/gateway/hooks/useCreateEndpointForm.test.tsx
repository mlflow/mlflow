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

  test('validates required configuration reactively for credential-free modes', () => {
    jest.mocked(useProviderConfigQuery).mockReturnValue({
      data: {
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
    } as any);
    const { result } = renderHook(() => {
      const state = useCreateEndpointForm({
        defaultProvider: 'vertex_ai',
        defaultModel: 'test-model',
        defaultSecretName: 'ambient',
      });
      return { ...state, complete: useCreateEndpointFormComplete(state.form.control) };
    });
    act(() => result.current.form.setValue('newSecret.authMode', 'default_chain'));
    expect(result.current.complete).toBe(false);
    act(() => result.current.form.setValue('newSecret.configFields.vertex_project', 'test-project'));
    expect(result.current.complete).toBe(true);
    act(() => result.current.form.setValue('newSecret.configFields.vertex_project', '   '));
    expect(result.current.complete).toBe(false);
  });

  test('requires all secret fields in a mode with multiple credentials', () => {
    jest.mocked(useProviderConfigQuery).mockReturnValue({
      data: {
        default_mode: 'access_keys',
        auth_modes: [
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
    } as any);
    const { result } = renderHook(() => {
      const state = useCreateEndpointForm({
        defaultProvider: 'bedrock',
        defaultModel: 'test-model',
        defaultSecretName: 'keys',
      });
      return { ...state, complete: useCreateEndpointFormComplete(state.form.control) };
    });
    act(() => {
      result.current.form.setValue('newSecret.authMode', 'access_keys');
      result.current.form.setValue('newSecret.secretFields', { aws_access_key_id: 'synthetic' });
    });
    expect(result.current.complete).toBe(false);
    act(() => result.current.form.setValue('newSecret.secretFields.aws_secret_access_key', 'synthetic'));
    expect(result.current.complete).toBe(true);
  });
});
