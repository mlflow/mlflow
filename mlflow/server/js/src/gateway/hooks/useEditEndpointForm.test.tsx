import { describe, jest, beforeEach, test, expect } from '@jest/globals';
import { renderHook, act } from '@testing-library/react';
import { useEditEndpointForm, type TrafficSplitModel } from './useEditEndpointForm';
import { useEndpointQuery } from './useEndpointQuery';
import { useEndpointsQuery } from './useEndpointsQuery';
import { useUpdateEndpointMutation } from './useUpdateEndpointMutation';
import { useCreateModelDefinitionMutation } from './useCreateModelDefinitionMutation';
import { useUpdateModelDefinitionMutation } from './useUpdateModelDefinitionMutation';
import { useCreateSecret } from './useCreateSecret';

jest.mock('../../common/utils/RoutingUtils', () => ({ useNavigate: () => jest.fn() }));
jest.mock('@mlflow/mlflow/src/common/utils/reactQueryHooks', () => ({
  useQueryClient: () => ({ invalidateQueries: jest.fn() }),
}));
jest.mock('./useEndpointsQuery');
jest.mock('./useEndpointQuery');
jest.mock('./useUpdateEndpointMutation');
jest.mock('./useCreateModelDefinitionMutation');
jest.mock('./useUpdateModelDefinitionMutation');
jest.mock('./useCreateSecret');

const mockMutation = () => ({ mutateAsync: jest.fn(), error: null, isLoading: false, reset: jest.fn() }) as any;

const buildModel = (apiKey: string): TrafficSplitModel => ({
  modelDefinitionName: 'model-def',
  provider: 'openai',
  modelName: 'gpt-4o',
  secretMode: 'new',
  existingSecretId: '',
  newSecret: { name: 'my-key', authMode: 'api_key', secretFields: { api_key: apiKey }, configFields: {} },
  weight: 100,
});

describe('useEditEndpointForm', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.mocked(useEndpointsQuery).mockReturnValue({ data: [] } as any);
    jest.mocked(useEndpointQuery).mockReturnValue({ data: undefined, isLoading: false, error: null } as any);
    jest.mocked(useUpdateEndpointMutation).mockReturnValue(mockMutation());
    jest.mocked(useCreateModelDefinitionMutation).mockReturnValue(mockMutation());
    jest.mocked(useUpdateModelDefinitionMutation).mockReturnValue(mockMutation());
    jest.mocked(useCreateSecret).mockReturnValue(mockMutation());
  });

  test('isFormComplete is false when a new API key contains non-ASCII characters', () => {
    const { result } = renderHook(() => useEditEndpointForm('ep-1'));

    act(() => {
      result.current.form.setValue('trafficSplitModels', [buildModel('가나다')]);
    });
    expect(result.current.isFormComplete).toBe(false);

    act(() => {
      result.current.form.setValue('trafficSplitModels', [buildModel('rkskek')]);
    });
    expect(result.current.isFormComplete).toBe(true);
  });

  test('tracks rate limit changes, clears limits, and preserves them on unrelated updates', async () => {
    const updateEndpoint = jest.fn().mockResolvedValue({} as never);
    jest.mocked(useUpdateEndpointMutation).mockReturnValue({
      mutateAsync: updateEndpoint,
      error: null,
      isLoading: false,
      reset: jest.fn(),
    } as any);
    jest.mocked(useEndpointQuery).mockReturnValue({
      data: {
        endpoint: {
          endpoint_id: 'ep-1',
          name: 'prod-chat',
          created_at: 1,
          last_updated_at: 1,
          usage_tracking: true,
          model_mappings: [
            {
              mapping_id: 'map-1',
              endpoint_id: 'ep-1',
              model_definition_id: 'md-1',
              weight: 1.0,
              linkage_type: 'PRIMARY',
              created_at: 1,
              model_definition: {
                model_definition_id: 'md-1',
                name: 'md-openai',
                secret_id: 'sec-1',
                secret_name: 'openai-key',
                provider: 'openai',
                model_name: 'gpt-4o',
                created_at: 1,
                last_updated_at: 1,
              },
            },
          ],
          rate_limit_config: {
            rate_limits: [{ key: 'SERVICE', requests: 100, renewal_period: 'MINUTE' }],
          },
        },
      },
      isLoading: false,
      error: null,
    } as any);

    const { result } = renderHook(() => useEditEndpointForm('ep-1'));
    expect(result.current.hasChanges).toBe(false);
    expect(result.current.isFormComplete).toBe(true);

    // Unrelated name update omits rate_limit_config so existing limits are preserved.
    await act(async () => {
      await result.current.handleNameUpdate('prod-chat-renamed');
    });
    expect(updateEndpoint).toHaveBeenCalledWith({
      endpointId: 'ep-1',
      name: 'prod-chat-renamed',
    });

    // Submitting form when only name changed also omits rate_limit_config.
    updateEndpoint.mockClear();
    act(() => {
      result.current.form.setValue('name', 'prod-chat-v2');
    });
    await act(async () => {
      await result.current.handleSubmit(result.current.form.getValues());
    });
    expect(updateEndpoint).toHaveBeenCalledTimes(1);
    expect(updateEndpoint.mock.calls[0][0]).not.toHaveProperty('rate_limit_config');

    // Duplicate rules mark form incomplete.
    act(() => {
      result.current.form.setValue('rateLimits', [
        { key: 'SERVICE', requests: '100', renewal_period: 'MINUTE' },
        { key: 'SERVICE', requests: '200', renewal_period: 'MINUTE' },
      ]);
    });
    expect(result.current.isFormComplete).toBe(false);

    // Clearing all rate limits triggers hasChanges and submits an empty rate_limits array.
    act(() => {
      result.current.form.setValue('rateLimits', []);
    });
    expect(result.current.hasChanges).toBe(true);
    expect(result.current.isFormComplete).toBe(true);

    updateEndpoint.mockClear();
    await act(async () => {
      await result.current.handleSubmit(result.current.form.getValues());
    });
    expect(updateEndpoint).toHaveBeenCalledWith(
      expect.objectContaining({
        endpointId: 'ep-1',
        rate_limit_config: { rate_limits: [] },
      }),
    );
  });
});
