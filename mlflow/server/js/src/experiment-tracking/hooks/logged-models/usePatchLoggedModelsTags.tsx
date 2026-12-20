import { useMutation } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { entries } from 'lodash';
import { fetchAPI, getAjaxUrl } from '@mlflow/mlflow/src/common/utils/FetchUtils';
import { encodeLoggedModelIdPathSegment } from '@databricks/web-shared/utils/encodeLoggedModelIdPathSegment';

export const usePatchLoggedModelsTags = ({ loggedModelId }: { loggedModelId?: string }) => {
  const { isLoading, error, mutateAsync } = useMutation<unknown, Error, Record<string, string>>({
    mutationFn: async (variables) => {
      const requestBody = {
        tags: entries(variables).map(([key, value]) => ({ key, value })),
      };

      return fetchAPI(
        getAjaxUrl(`ajax-api/2.0/mlflow/logged-models/${encodeLoggedModelIdPathSegment(loggedModelId ?? '')}/tags`),
        {
          method: 'PATCH',
          body: requestBody,
        },
      );
    },
  });

  return {
    isLoading,
    error,
    patch: mutateAsync,
  } as const;
};
