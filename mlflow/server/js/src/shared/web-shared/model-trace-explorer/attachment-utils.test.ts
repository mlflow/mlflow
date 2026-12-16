import { beforeEach, describe, expect, it, jest } from '@jest/globals';
import { renderHook, waitFor } from '@testing-library/react';

import { useAttachmentUrl } from './attachment-utils';

jest.mock('./ModelTraceExplorer.request.utils', () => ({
  getAjaxUrl: (url: string) => url,
  fetchOrFail: jest.fn(() =>
    Promise.resolve({ arrayBuffer: () => Promise.resolve(new TextEncoder().encode('attachment-bytes').buffer) }),
  ),
}));

describe('useAttachmentUrl', () => {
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

  const blobTypeFor = async (contentType: string) => {
    const uri = `mlflow-attachment://att-1?content_type=${encodeURIComponent(contentType)}&trace_id=tr-1`;
    const { result } = renderHook(() => useAttachmentUrl(uri));
    await waitFor(() => expect(result.current.url).not.toBeNull());
    expect(result.current.contentType).toBe(contentType);
    return blobsByUrl.get(result.current.url as string)?.type;
  };

  it('keeps the declared type for media rendered inline', async () => {
    expect(await blobTypeFor('image/png')).toBe('image/png');
    expect(await blobTypeFor('audio/wav')).toBe('audio/wav');
  });

  it('does not create blob URLs with a declared type that is not rendered inline', async () => {
    expect(await blobTypeFor('text/html')).toBe('application/octet-stream');
    expect(await blobTypeFor('application/xhtml+xml')).toBe('application/octet-stream');
    expect(await blobTypeFor('image/svg+xml')).toBe('application/octet-stream');
  });
});
