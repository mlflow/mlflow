import { useEffect } from 'react';
import type { TraceTokenCache } from '@databricks/web-shared/traces-table';

/**
 * Recover a stale `?page=N` deep-link: the token cache is memory-only, so on a fresh load it can't
 * walk to page N's cursor. When we're settled on a deep page whose cursor is unknown, reset to 1.
 */
export const useTracesV4StalePageReset = ({
  pageIndex,
  isLoading,
  tokenCache,
  setPageIndex,
}: {
  pageIndex: number;
  isLoading: boolean;
  tokenCache: TraceTokenCache;
  setPageIndex: (next: number) => void;
}): void => {
  // Read at render time (like `page.hasNext`) into a primitive so the effect keys off a stable bool
  // rather than the per-render token-cache wrapper.
  const isCurrentPageKnown = tokenCache.isPageKnown(pageIndex);
  useEffect(() => {
    if (pageIndex > 1 && !isLoading && !isCurrentPageKnown) {
      setPageIndex(1);
    }
  }, [pageIndex, isLoading, isCurrentPageKnown, setPageIndex]);
};
