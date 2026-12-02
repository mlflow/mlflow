import { useMutation, useQueryClient } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { GatewayApi } from '../api';
import { GatewayQueryKeys } from './queryKeys';
import type { CreateEndpointRequest, CreateEndpointResponse } from '../types';

export const useCreateEndpointMutation = () => {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (request: CreateEndpointRequest) => GatewayApi.createEndpoint(request),
    onSuccess: () => {
      queryClient.invalidateQueries(GatewayQueryKeys.endpoints);
    },
  });
};
