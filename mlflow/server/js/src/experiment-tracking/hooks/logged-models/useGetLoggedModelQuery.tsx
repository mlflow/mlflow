import { type QueryFunctionContext, useQuery, useQueryClient } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import type { LoggedModelProto } from '../../types';
import { fetchAPI, getAjaxUrl } from '@mlflow/mlflow/src/common/utils/FetchUtils';
import { encodeLoggedModelIdPathSegment } from '@databricks/web-shared/utils/encodeLoggedModelIdPathSegment';
import { useCallback } from 'react';

type UseGetLoggedModelQueryResponseType = {
  model: LoggedModelProto;
};

type UseGetLoggedModelQueryKey = ['GET_LOGGED_MODEL', string];

const getQueryKey = (loggedModelId: string): UseGetLoggedModelQueryKey => ['GET_LOGGED_MODEL', loggedModelId] as const;

const queryFn = async ({
  queryKey: [, loggedModelId],
}: QueryFunctionContext<UseGetLoggedModelQueryKey>): Promise<UseGetLoggedModelQueryResponseType> =>
  fetchAPI(getAjaxUrl(`ajax-api/2.0/mlflow/logged-models/${encodeLoggedModelIdPathSegment(loggedModelId)}`));

export const getLoggedModelQueryOptions = (loggedModelId: string) => ({
  queryKey: getQueryKey(loggedModelId),
  queryFn,
  refetchOnWindowFocus: false as const,
  retry: false as const,
});

/**
 * Retrieve logged model from API based on its ID
 */
export const useGetLoggedModelQuery = ({
  loggedModelId,
  enabled = true,
}: {
  loggedModelId?: string;
  enabled?: boolean;
}) => {
  const { data, isLoading, isFetching, refetch, error } = useQuery<
    UseGetLoggedModelQueryResponseType,
    Error,
    UseGetLoggedModelQueryResponseType,
    UseGetLoggedModelQueryKey
  >({
    ...getLoggedModelQueryOptions(loggedModelId ?? ''),
    cacheTime: 0,
    enabled,
  });

  return {
    isLoading,
    isFetching,
    data: data?.model,
    refetch,
    error,
  } as const;
};

/**
 * Lazy query function to retrieve logged model from API based on its ID
 */
export const useGetLoggedModelLazyQuery = () => {
  const client = useQueryClient();
  return useCallback(
    (modelId: string) => client.ensureQueryData({ queryKey: getQueryKey(modelId), queryFn }),
    [client],
  );
};

/**
 * A non-hook version of useGetLoggedModelQuery that can be used in async functions.
 * @deprecated Use useGetLoggedModelQuery instead. This function is provided for backward compatibility for legacy class-based components.
 */
export const asyncGetLoggedModel = async (
  loggedModelId: string,
  failSilently = false,
): Promise<UseGetLoggedModelQueryResponseType | undefined> => {
  try {
    const data = await fetchAPI(
      getAjaxUrl(`ajax-api/2.0/mlflow/logged-models/${encodeLoggedModelIdPathSegment(loggedModelId)}`),
    );
    return data;
  } catch (error) {
    if (failSilently) {
      return undefined;
    }
    throw error;
  }
};
