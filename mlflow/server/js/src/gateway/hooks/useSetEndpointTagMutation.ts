import { useMutation, useQueryClient } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { GatewayApi } from '../api';
import { GatewayQueryKeys } from './queryKeys';
import type { SetEndpointTagRequest } from '../types';

export const useSetEndpointTagMutation = () => {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (request: SetEndpointTagRequest) => GatewayApi.setEndpointTag(request),
    onSuccess: () => {
      queryClient.invalidateQueries(GatewayQueryKeys.endpoints);
    },
  });
};
