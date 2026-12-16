import { jest, describe, it, expect, beforeEach } from '@jest/globals';

import { fetchAndDownload } from './attachment-utils';
import { fetchOrFail } from './ModelTraceExplorer.request.utils';

jest.mock('./ModelTraceExplorer.request.utils', () => ({
  getAjaxUrl: (url: string) => url,
  fetchOrFail: jest.fn(),
}));

describe('fetchAndDownload', () => {
  const createdBlobs: Blob[] = [];

  beforeEach(() => {
    createdBlobs.length = 0;
    URL.createObjectURL = jest.fn((blob: Blob) => {
      createdBlobs.push(blob);
      return 'blob:mock';
    });
    URL.revokeObjectURL = jest.fn();
    jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  });

  it.each([
    ['image/svg+xml', 'application/octet-stream'],
    ['text/html', 'application/octet-stream'],
    ['video/mp4', 'application/octet-stream'],
    ['image/png\0', 'application/octet-stream'],
    ['image/png', 'image/png'],
  ])('downloads a %s attachment as a %s blob', async (contentType, expectedType) => {
    jest
      .mocked(fetchOrFail)
      .mockResolvedValue({ arrayBuffer: () => Promise.resolve(new ArrayBuffer(8)) } as unknown as Response);

    await fetchAndDownload('tr-1', 'att-1', contentType);

    expect(createdBlobs).toHaveLength(1);
    expect(createdBlobs[0].type).toBe(expectedType);
  });
});
