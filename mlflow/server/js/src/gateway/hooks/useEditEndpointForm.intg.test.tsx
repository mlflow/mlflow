import React from 'react';
import { afterEach, beforeEach, describe, expect, jest, test } from '@jest/globals';
import { act, renderHook, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import { GatewayApi } from '../api';
import { useEditEndpointForm, type EditEndpointFormData } from './useEditEndpointForm';
import { useEndpointQuery } from './useEndpointQuery';
import { useEndpointsQuery } from './useEndpointsQuery';
import type { Endpoint } from '../types';

const mockNavigate = jest.fn();
jest.mock('../../common/utils/RoutingUtils', () => ({
  ...jest.requireActual<typeof import('../../common/utils/RoutingUtils')>('../../common/utils/RoutingUtils'),
  useNavigate: () => mockNavigate,
}));
jest.mock('./useEndpointQuery');
jest.mock('./useEndpointsQuery');

const endpoint: Endpoint = {
  endpoint_id: 'ep-1',
  name: 'test-endpoint',
  created_at: 1700000000000,
  last_updated_at: 1700000000000,
  model_mappings: [
    {
      mapping_id: 'mapping-1',
      endpoint_id: 'ep-1',
      model_definition_id: 'model-1',
      linkage_type: 'PRIMARY',
      weight: 1,
      created_at: 1700000000000,
      model_definition: {
        model_definition_id: 'model-1',
        name: 'test-model',
        provider: 'openai',
        model_name: 'gpt-4o',
        secret_id: 'secret-1',
        secret_name: 'test-key',
        endpoint_count: 1,
        created_at: 1700000000000,
        last_updated_at: 1700000000000,
      },
    },
  ],
};

function setup() {
  const client = new QueryClient({ defaultOptions: { mutations: { retry: false } } });
  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  );
  return renderHook(() => useEditEndpointForm('ep-1'), { wrapper });
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function valuesForStage(values: EditEndpointFormData, stage: string): EditEndpointFormData {
  const model = { ...values.trafficSplitModels[0] };
  if (stage === 'createSecret') {
    model.secretMode = 'new';
    model.newSecret = {
      name: 'new-key',
      authMode: 'api_key',
      secretFields: { api_key: 'synthetic-test-key' },
      configFields: {},
    };
  } else if (stage === 'createModelDefinition') {
    model.modelDefinitionId = undefined;
  } else if (stage === 'updateModelDefinition') {
    model.modelName = 'gpt-4o-mini';
  }
  return { ...values, trafficSplitModels: [model] };
}

const responses = {
  createSecret: { secret: { secret_id: 'new-secret' } },
  createModelDefinition: { model_definition: { model_definition_id: 'new-model' } },
  updateModelDefinition: { model_definition: endpoint.model_mappings![0].model_definition! },
  updateEndpoint: { endpoint },
};

describe('endpoint edit submission', () => {
  beforeEach(() => {
    mockNavigate.mockClear();
    jest.mocked(useEndpointQuery).mockReturnValue({ data: { endpoint }, isLoading: false, error: null } as any);
    jest.mocked(useEndpointsQuery).mockReturnValue({ data: [endpoint] } as any);
    jest.spyOn(GatewayApi, 'createSecret').mockResolvedValue(responses.createSecret as any);
    jest.spyOn(GatewayApi, 'createModelDefinition').mockResolvedValue(responses.createModelDefinition as any);
    jest.spyOn(GatewayApi, 'updateModelDefinition').mockResolvedValue(responses.updateModelDefinition);
    jest.spyOn(GatewayApi, 'updateEndpoint').mockResolvedValue(responses.updateEndpoint);
  });
  afterEach(() => {
    jest.restoreAllMocks();
  });

  test.each(['createSecret', 'createModelDefinition', 'updateModelDefinition', 'updateEndpoint'] as const)(
    'shows a %s failure and clears it on a successful retry',
    async (stage) => {
      const error = new Error(`${stage} failed`);
      const request = deferred<any>();
      jest.mocked(GatewayApi[stage]).mockReturnValueOnce(request.promise);
      const { result } = setup();
      const values = valuesForStage(result.current.form.getValues(), stage);
      let submission: Promise<void>;
      act(() => {
        submission = result.current.handleSubmit(values);
      });
      await waitFor(() => expect(GatewayApi[stage]).toHaveBeenCalledTimes(1));
      expect(result.current.isSubmitting).toBe(true);
      expect(result.current.mutationError).toBeNull();
      await act(async () => {
        request.reject(error);
        await submission;
      });
      expect(result.current.mutationError).toBe(error);
      expect(result.current.isSubmitting).toBe(false);
      expect(mockNavigate).not.toHaveBeenCalled();
      if (stage !== 'updateEndpoint') expect(GatewayApi.updateEndpoint).not.toHaveBeenCalled();
      const retry = deferred<any>();
      jest.mocked(GatewayApi[stage]).mockReturnValueOnce(retry.promise);
      act(() => {
        submission = result.current.handleSubmit(values);
      });
      await waitFor(() => expect(GatewayApi[stage]).toHaveBeenCalledTimes(2));
      expect(result.current.mutationError).toBeNull();
      expect(result.current.isSubmitting).toBe(true);
      await act(async () => {
        retry.resolve(responses[stage]);
        await submission;
      });
      expect(result.current.mutationError).toBeNull();
      expect(result.current.isSubmitting).toBe(false);
      expect(mockNavigate).toHaveBeenCalledTimes(1);
      expect(GatewayApi.updateEndpoint).toHaveBeenLastCalledWith(
        expect.objectContaining({ endpoint_id: 'ep-1', model_configs: expect.any(Array) }),
      );
    },
  );

  test('ignores a second Save and Cancel while a save is pending', async () => {
    const request = deferred<any>();
    jest.mocked(GatewayApi.createSecret).mockReturnValueOnce(request.promise);
    const { result } = setup();
    const values = valuesForStage(result.current.form.getValues(), 'createSecret');
    act(() => result.current.form.setValue('name', 'edited-name', { shouldDirty: true }));
    let submission: Promise<void>;
    act(() => {
      submission = result.current.handleSubmit(values);
      void result.current.handleSubmit(values);
      result.current.handleCancel();
    });
    await waitFor(() => expect(GatewayApi.createSecret).toHaveBeenCalledTimes(1));
    expect(result.current.isSubmitting).toBe(true);
    expect(result.current.form.getValues('name')).toBe('edited-name');
    await act(async () => {
      request.reject(new Error('Key creation failed'));
      await submission;
    });
    expect(result.current.mutationError?.message).toBe('Key creation failed');
    expect(result.current.isSubmitting).toBe(false);
    expect(mockNavigate).not.toHaveBeenCalled();
    await act(async () => {
      await result.current.handleSubmit(values);
    });
    expect(GatewayApi.createSecret).toHaveBeenCalledTimes(2);
    expect(mockNavigate).toHaveBeenCalledTimes(1);
  });

  test('shows a fallback model failure after primary models finish', async () => {
    const request = deferred<any>();
    jest.mocked(GatewayApi.createModelDefinition).mockReturnValueOnce(request.promise);
    const { result } = setup();
    const values = result.current.form.getValues();
    const fallback = {
      ...values.trafficSplitModels[0],
      modelDefinitionId: undefined,
      fallbackOrder: 1,
    };
    let submission: Promise<void>;
    act(() => {
      submission = result.current.handleSubmit({ ...values, fallbackModels: [fallback] });
    });
    await waitFor(() => expect(GatewayApi.createModelDefinition).toHaveBeenCalledTimes(1));
    expect(result.current.isSubmitting).toBe(true);
    expect(GatewayApi.updateEndpoint).not.toHaveBeenCalled();
    await act(async () => {
      request.reject(new Error('Fallback creation failed'));
      await submission;
    });
    expect(result.current.mutationError?.message).toBe('Fallback creation failed');
    expect(result.current.isSubmitting).toBe(false);
    expect(GatewayApi.updateEndpoint).not.toHaveBeenCalled();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  test('retains an earlier parallel failure and waits for the remaining model before allowing retry', async () => {
    const first = deferred<any>();
    const second = deferred<any>();
    jest
      .mocked(GatewayApi.createModelDefinition)
      .mockReturnValueOnce(first.promise)
      .mockReturnValueOnce(second.promise);
    const { result } = setup();
    const values = valuesForStage(result.current.form.getValues(), 'createModelDefinition');
    values.trafficSplitModels = [
      { ...values.trafficSplitModels[0], weight: 50 },
      { ...values.trafficSplitModels[0], modelName: 'gpt-4o-mini', weight: 50 },
    ];
    let submission: Promise<void>;
    act(() => {
      submission = result.current.handleSubmit(values);
    });
    await waitFor(() => expect(GatewayApi.createModelDefinition).toHaveBeenCalledTimes(2));
    const error = new Error('First model failed');
    await act(async () => first.reject(error));
    expect(result.current.isSubmitting).toBe(true);
    await act(async () => {
      second.resolve(responses.createModelDefinition);
      await submission;
    });
    expect(result.current.mutationError).toBe(error);
    expect(result.current.isSubmitting).toBe(false);
    expect(GatewayApi.updateEndpoint).not.toHaveBeenCalled();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  test('shows validation errors thrown before a mutation', async () => {
    const { result } = setup();
    const values = valuesForStage(result.current.form.getValues(), 'createModelDefinition');
    values.trafficSplitModels[0].modelName = '';
    await act(async () => result.current.handleSubmit(values));
    expect(result.current.mutationError?.message).toBe(
      'Provider and model name are required to create a model definition',
    );
    expect(result.current.isSubmitting).toBe(false);
    expect(GatewayApi.updateEndpoint).not.toHaveBeenCalled();
    expect(mockNavigate).not.toHaveBeenCalled();
  });
  test('keeps a pending inline update observed when canceling form edits', async () => {
    const { result } = setup();
    const request = deferred<any>();
    jest.mocked(GatewayApi.updateEndpoint).mockReturnValueOnce(request.promise);
    let update: Promise<void>;
    act(() => {
      update = result.current.handleUsageTrackingUpdate(true);
    });
    await waitFor(() => expect(result.current.isSubmitting).toBe(true));
    act(() => result.current.handleCancel());
    expect(result.current.isSubmitting).toBe(true);
    const error = new Error('Inline update failed');
    await act(async () => {
      request.reject(error);
      await update;
    });
    await waitFor(() => expect(result.current.mutationError).toBe(error));
    expect(result.current.isSubmitting).toBe(false);
  });

  test('clears a final endpoint update failure on cancel', async () => {
    const { result } = setup();
    jest.mocked(GatewayApi.updateEndpoint).mockRejectedValueOnce(new Error('Endpoint update failed'));
    await act(async () => result.current.handleSubmit(result.current.form.getValues()));
    await waitFor(() => expect(result.current.mutationError?.message).toBe('Endpoint update failed'));
    act(() => result.current.handleCancel());
    await waitFor(() => expect(result.current.mutationError).toBeNull());
  });

  test.each(['rename', 'usage tracking', 'cancel'])('clears a Save error before %s', async (action) => {
    const { result } = setup();
    jest.mocked(GatewayApi.createModelDefinition).mockRejectedValueOnce(new Error('Model creation failed'));
    await act(async () => {
      await result.current.handleSubmit(valuesForStage(result.current.form.getValues(), 'createModelDefinition'));
    });
    expect(result.current.mutationError?.message).toBe('Model creation failed');
    if (action === 'cancel') {
      act(() => result.current.handleCancel());
      expect(result.current.mutationError).toBeNull();
      return;
    }
    const error = new Error('Inline update failed');
    jest.mocked(GatewayApi.updateEndpoint).mockRejectedValueOnce(error);
    await act(async () => {
      if (action === 'rename') {
        await expect(result.current.handleNameUpdate('new-name')).rejects.toBe(error);
      } else {
        await result.current.handleUsageTrackingUpdate(true);
      }
    });
    await waitFor(() => expect(result.current.mutationError).toBe(error));
    expect(result.current.isSubmitting).toBe(false);
    if (action === 'usage tracking') expect(result.current.form.getValues('usageTracking')).toBe(false);
  });
});
