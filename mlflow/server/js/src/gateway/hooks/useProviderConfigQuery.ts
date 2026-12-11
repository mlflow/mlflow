import type { QueryFunctionContext } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { useQuery } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { GatewayApi } from '../api';
import type { ProviderConfig } from '../types';

const queryFn = ({ queryKey }: QueryFunctionContext<ProviderConfigQueryKey>) => {
  const [, { provider }] = queryKey;
  return GatewayApi.getProviderConfig(provider);
};

type ProviderConfigQueryKey = ['gateway_provider_config', { provider: string }];

export const getProviderConfigQueryOptions = ({ provider }: { provider: string }) => ({
  queryKey: ['gateway_provider_config', { provider }] as ProviderConfigQueryKey,
  queryFn,
  retry: false,
  staleTime: Infinity,
  refetchOnWindowFocus: false,
  enabled: Boolean(provider),
});

export const useProviderConfigQuery = ({ provider }: { provider: string }) => {
  const queryResult = useQuery<ProviderConfig, Error, ProviderConfig, ProviderConfigQueryKey>(
    getProviderConfigQueryOptions({ provider }),
  );

  return {
    data: queryResult.data,
    error: queryResult.error ?? undefined,
    isLoading: queryResult.isLoading,
    refetch: queryResult.refetch,
  };
};
