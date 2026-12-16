import { describe, expect, it } from '@jest/globals';
import { render, screen } from '@testing-library/react';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { DownloadLink, exceedsRenderSizeLimit, getAttachmentBlobType, getMaxRenderSize } from './media-rendering-utils';

describe('getAttachmentBlobType', () => {
  it.each(['image/png', 'audio/wav', 'video/mp4', 'application/pdf'])(
    'keeps %s, which the UI can render inline',
    (contentType) => {
      expect(getAttachmentBlobType(contentType)).toBe(contentType);
    },
  );

  it.each([
    'text/html',
    'application/xhtml+xml',
    'text/xml',
    'application/json',
    'image/svg+xml',
    'image/SVG+XML',
    'image/svg+xml; charset=utf-8',
    'image/png\0',
    'image/png\u00e9',
  ])('uses application/octet-stream for %j', (contentType) => {
    expect(getAttachmentBlobType(contentType)).toBe('application/octet-stream');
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
