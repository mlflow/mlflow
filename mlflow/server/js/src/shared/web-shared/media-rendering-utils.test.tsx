import { describe, expect, it } from '@jest/globals';
import { render, screen } from '@testing-library/react';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { DownloadLink, exceedsRenderSizeLimit, getAttachmentBlobType, getMaxRenderSize } from './media-rendering-utils';

describe('getAttachmentBlobType', () => {
  it.each([
    ['image/png', 1024],
    ['audio/wav', 1024],
    ['video/mp4', 1024],
    ['application/pdf', 1024],
  ])('keeps %s when it is rendered inline', (contentType, contentLength) => {
    expect(getAttachmentBlobType(contentType, contentLength)).toBe(contentType);
  });

  it.each([
    ['text/html', 0],
    ['text/html', 1024],
    ['application/xhtml+xml', 1024],
    ['text/xml', 1024],
    ['application/json', 1024],
    ['image/svg+xml', 1024],
    ['image/SVG+XML', 1024],
    ['image/svg+xml; charset=utf-8', 1024],
    ['image/svg+xml', 11 * 1024 * 1024],
    ['application/pdf', 21 * 1024 * 1024],
  ])('uses application/octet-stream for %s (%d bytes)', (contentType, contentLength) => {
    expect(getAttachmentBlobType(contentType, contentLength)).toBe('application/octet-stream');
  });
});

describe('getMaxRenderSize', () => {
  it('does not render SVG inline', () => {
    expect(getMaxRenderSize('image/svg+xml')).toBe(0);
    expect(exceedsRenderSizeLimit('image/svg+xml', 1024)).toBe(true);
  });
});

describe('DownloadLink', () => {
  const renderLink = (filename?: string) =>
    render(
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <DownloadLink
            url="blob:http://localhost/abc"
            contentType="text/html"
            contentLength={10}
            filename={filename}
          />
        </DesignSystemProvider>
      </IntlProvider>,
    );

  it('sets the download attribute when no filename is given', () => {
    renderLink();
    expect(screen.getByRole('link')).toHaveAttribute('download', 'attachment');
  });

  it('uses the given filename for the download attribute', () => {
    renderLink('attachment-123');
    expect(screen.getByRole('link')).toHaveAttribute('download', 'attachment-123');
  });
});
