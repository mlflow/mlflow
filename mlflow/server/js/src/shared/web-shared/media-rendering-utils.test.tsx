import { describe, expect, it } from '@jest/globals';
import { render, screen } from '@testing-library/react';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { DownloadLink, exceedsRenderSizeLimit, getAttachmentBlobType, getMaxRenderSize } from './media-rendering-utils';

describe('getAttachmentBlobType', () => {
  it.each([
    ['image/png', 'image/png'],
    ['audio/wav', 'audio/wav'],
    ['video/mp4', 'video/mp4'],
    ['application/pdf', 'application/pdf'],
    ['image/PNG', 'image/png'],
    [' image/png; charset=utf-8', 'image/png'],
  ])('uses the media type of %j', (contentType, expected) => {
    expect(getAttachmentBlobType(contentType)).toBe(expected);
  });

  it.each([
    'text/html',
    'application/xhtml+xml',
    'text/xml',
    'application/json',
    'image/svg+xml',
    'image/SVG+XML',
    'image/svg+xml; charset=utf-8',
    'image/foo+xml',
    'image/vnd.foo+xml',
    'image/xml',
    'video/x+xml',
    'audio/x+XML',
    'image/png\0',
    'image/png\u00e9',
    'image/png,text/html',
    'video/mp4, text/html',
    'audio/wav,text/html',
    'application/pdf,text/html',
    'image/',
    'image/x y',
  ])('uses application/octet-stream for %j', (contentType) => {
    expect(getAttachmentBlobType(contentType)).toBe('application/octet-stream');
  });
});

describe('getMaxRenderSize', () => {
  it.each(['image/svg+xml', 'image/png,text/html', 'text/html'])('does not render %j inline', (contentType) => {
    expect(getMaxRenderSize(contentType)).toBe(0);
    expect(exceedsRenderSizeLimit(contentType, 1024)).toBe(true);
  });

  it('renders well-formed media types inline', () => {
    expect(getMaxRenderSize('image/png')).toBe(10 * 1024 * 1024);
    expect(getMaxRenderSize('application/pdf')).toBe(20 * 1024 * 1024);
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
