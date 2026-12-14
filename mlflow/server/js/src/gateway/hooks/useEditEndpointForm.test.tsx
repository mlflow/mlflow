import { describe, jest, beforeEach, test, expect } from '@jest/globals';
import { renderHook, act } from '@testing-library/react';
import { useEditEndpointForm, type TrafficSplitModel } from './useEditEndpointForm';
import { useEndpointQuery } from './useEndpointQuery';
import { useEndpointsQuery } from './useEndpointsQuery';
import { useUpdateEndpointMutation } from './useUpdateEndpointMutation';
import { useEndpointTracingModeUpdates } from './useUpdateEndpointTracingModeMutation';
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
jest.mock('./useUpdateEndpointTracingModeMutation');
jest.mock('./useCreateModelDefinitionMutation');
jest.mock('./useUpdateModelDefinitionMutation');
jest.mock('./useCreateSecret');

const mockMutation = () => ({ mutateAsync: jest.fn(), error: null, isLoading: false, reset: jest.fn() }) as any;
const mockTracingModeUpdates = (overrides: Record<string, unknown> = {}) =>
  ({
    updateTracingMode: jest.fn(),
    isUpdating: false,
    isUpdatingNow: jest.fn(() => false),
    pendingMode: undefined,
    error: null,
    ...overrides,
  }) as any;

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
    jest.mocked(useEndpointTracingModeUpdates).mockReturnValue(mockTracingModeUpdates());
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

  const mockStoredEndpoint = (endpoint: Record<string, unknown>) =>
    jest.mocked(useEndpointQuery).mockReturnValue({
      data: { endpoint: { endpoint_id: 'ep-1', name: 'ep', model_mappings: [], ...endpoint } },
      isLoading: false,
      error: null,
    } as any);

  test.each([
    [{ usage_tracking: true, exclude_content: false }, 'metadata_only'],
    [{ usage_tracking: false, exclude_content: false }, 'metadata_only'],
    [{ usage_tracking: true, exclude_content: true }, 'off'],
    [{ usage_tracking: true, exclude_content: true }, 'full'],
  ] as const)('handleTracingModeUpdate saves a new mode (stored %j -> %s)', async (stored, mode) => {
    const tracingModeUpdates = mockTracingModeUpdates();
    jest.mocked(useEndpointTracingModeUpdates).mockReturnValue(tracingModeUpdates);
    mockStoredEndpoint(stored);
    const { result } = renderHook(() => useEditEndpointForm('ep-1'));

    await act(() => result.current.handleTracingModeUpdate(mode));

    expect(useEndpointTracingModeUpdates).toHaveBeenCalledWith('ep-1');
    expect(tracingModeUpdates.updateTracingMode).toHaveBeenCalledWith(mode);
  });

  test('tracingMode shows the stored mode, or the one being saved', () => {
    mockStoredEndpoint({ usage_tracking: true, exclude_content: true });
    const { result, rerender } = renderHook(() => useEditEndpointForm('ep-1'));
    expect(result.current.tracingMode).toBe('metadata_only');
    expect(result.current.isSubmitting).toBe(false);

    jest
      .mocked(useEndpointTracingModeUpdates)
      .mockReturnValue(mockTracingModeUpdates({ isUpdating: true, pendingMode: 'off' }));
    rerender();
    expect(result.current.tracingMode).toBe('off');
    expect(result.current.isSubmitting).toBe(true);
  });

  test('handleTracingModeUpdate skips the stored mode and changes while an update of the endpoint runs', async () => {
    const tracingModeUpdates = mockTracingModeUpdates();
    jest.mocked(useEndpointTracingModeUpdates).mockReturnValue(tracingModeUpdates);
    mockStoredEndpoint({ usage_tracking: true, exclude_content: true });
    const { result } = renderHook(() => useEditEndpointForm('ep-1'));

    await act(() => result.current.handleTracingModeUpdate('metadata_only'));
    expect(tracingModeUpdates.updateTracingMode).not.toHaveBeenCalled();

    // Checked when the change is made, so it also covers one before the update re-rendered
    tracingModeUpdates.isUpdatingNow.mockReturnValue(true);
    await act(() => result.current.handleTracingModeUpdate('full'));
    expect(tracingModeUpdates.updateTracingMode).not.toHaveBeenCalled();
  });

  test('tracing mode errors are reported separately from the page error', () => {
    jest.mocked(useUpdateEndpointMutation).mockReturnValue({ ...mockMutation(), error: new Error('save failed') });
    jest
      .mocked(useEndpointTracingModeUpdates)
      .mockReturnValue(mockTracingModeUpdates({ error: new Error('mode failed') }));
    mockStoredEndpoint({ usage_tracking: true });
    const { result } = renderHook(() => useEditEndpointForm('ep-1'));

    expect(result.current.mutationError?.message).toBe('save failed');
    expect(result.current.tracingModeError?.message).toBe('mode failed');
  });

  test('Save changes does not resend the tracing mode', async () => {
    const updateMutation = mockMutation();
    const tracingModeUpdates = mockTracingModeUpdates();
    jest.mocked(useUpdateEndpointMutation).mockReturnValue(updateMutation);
    jest.mocked(useEndpointTracingModeUpdates).mockReturnValue(tracingModeUpdates);
    mockStoredEndpoint({ usage_tracking: true, exclude_content: true });
    const { result } = renderHook(() => useEditEndpointForm('ep-1'));

    await act(() =>
      result.current.handleSubmit({
        ...result.current.form.getValues(),
        trafficSplitModels: [{ ...buildModel('sk-test'), modelDefinitionId: 'md-1' }],
      }),
    );

    expect(updateMutation.mutateAsync).toHaveBeenCalledTimes(1);
    expect(tracingModeUpdates.updateTracingMode).not.toHaveBeenCalled();
    const payload = updateMutation.mutateAsync.mock.calls[0][0];
    expect(payload).not.toHaveProperty('usage_tracking');
    expect(payload).not.toHaveProperty('exclude_content');
  });
});
