import { useCallback, useMemo } from 'react';
import { useSearchParamSelector, type Location } from '@mlflow/mlflow/src/common/utils/RoutingUtils';

export const SPAN_ID_PARAM = 'spanId';

export const withoutSpan = (params: URLSearchParams) => {
  params.delete(SPAN_ID_PARAM);
  return params.toString();
};

export const selectTracesV4PageLocation = ({ pathname, search, hash }: Location) => ({
  pathname,
  search: `?${withoutSpan(new URLSearchParams(search))}`,
  hash,
});

/** Span selection belongs to the drawer; the table and saved views do not consume it. */
export const useTracesV4SearchParams = () => {
  const [query, setParams] = useSearchParamSelector(withoutSpan);
  return [useMemo(() => new URLSearchParams(query), [query]), setParams] as const;
};

export const useTracesV4SelectSpan = () => {
  const [, setSearchParams] = useTracesV4SearchParams();
  return useCallback(
    (spanId?: string) => {
      setSearchParams(
        (params) => {
          if (spanId) params.set(SPAN_ID_PARAM, spanId);
          else params.delete(SPAN_ID_PARAM);
          return params;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );
};
