import { jest, describe, it, expect, beforeEach } from '@jest/globals';
import { renderHook, waitFor } from '@testing-library/react';

import { QueryClient, QueryClientProvider } from '../../query-client/queryClient';
import { useTraceAttachment } from './useTraceAttachment';

jest.mock('@mlflow/mlflow/src/common/utils/FetchUtils', () => ({
  fetchOrFail: jest.fn(() => Promise.resolve({ blob: () => Promise.resolve(new Blob(['attachment-bytes'])) })),
}));

describe('useTraceAttachment', () => {
  const blobsByUrl = new Map<string, Blob>();

  beforeEach(() => {
    blobsByUrl.clear();
    let counter = 0;
    URL.createObjectURL = jest.fn((blob: Blob) => {
      const url = `blob:mock-${counter++}`;
      blobsByUrl.set(url, blob);
      return url;
    });
    URL.revokeObjectURL = jest.fn();
  });

  it('creates a separate object URL for each content type of the same attachment', async () => {
    const queryClient = new QueryClient();
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    );

    const { result: htmlResult } = renderHook(
      () => useTraceAttachment({ traceId: 'tr-1', attachmentId: 'att-1', contentType: 'text/html' }),
      { wrapper },
    );
    await waitFor(() => expect(htmlResult.current.objectUrl).not.toBeNull());

    const { result: pdfResult } = renderHook(
      () => useTraceAttachment({ traceId: 'tr-1', attachmentId: 'att-1', contentType: 'application/pdf' }),
      { wrapper },
    );
    await waitFor(() => expect(pdfResult.current.objectUrl).not.toBeNull());

    const { result: videoResult } = renderHook(
      () => useTraceAttachment({ traceId: 'tr-1', attachmentId: 'att-1', contentType: 'video/mp4' }),
      { wrapper },
    );
    await waitFor(() => expect(videoResult.current.objectUrl).not.toBeNull());

    expect(blobsByUrl.get(htmlResult.current.objectUrl as string)?.type).toBe('application/octet-stream');
    expect(blobsByUrl.get(pdfResult.current.objectUrl as string)?.type).toBe('application/pdf');
    expect(blobsByUrl.get(videoResult.current.objectUrl as string)?.type).toBe('application/octet-stream');
  });
});
