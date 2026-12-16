/**
 * Shared utilities for deciding whether to auto-render media content inline
 * or show a download link instead. Used by both trace attachment rendering
 * and artifact viewing.
 */

import { Typography } from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';

// Auto-render size thresholds (bytes). Files exceeding these show a download link.
const MAX_IMAGE_RENDER_BYTES = 10 * 1024 * 1024; // 10 MB
const MAX_AUDIO_RENDER_BYTES = 50 * 1024 * 1024; // 50 MB
const MAX_PDF_RENDER_BYTES = 20 * 1024 * 1024; // 20 MB
const MAX_VIDEO_RENDER_BYTES = 50 * 1024 * 1024; // 50 MB

// A MIME type essence (`type/subtype`, no parameters) made only of RFC 9110 token characters.
const MEDIA_TYPE_ESSENCE = /^(image|audio|video)\/[a-z0-9!#$%&'*+.^_`|~-]+$/;

/**
 * Returns the normalized essence (e.g. `image/png`) of a content type that the UI may render
 * inline as media, or null if it may not.
 *
 * Content types of trace attachments come from whoever wrote the trace, so this is strict:
 * anything that is not a well-formed image, audio, video or PDF type is rejected. Browsers
 * read some malformed values as a different type (e.g. `image/png,text/html` as `text/html`),
 * and the Blob constructor turns values with non-printable characters into an empty type.
 */
function getRenderableMediaType(contentType: string): string | null {
  const essence = contentType.split(';')[0].trim().toLowerCase();
  // SVG is never rendered inline. `<img>` needs an `image/svg+xml` blob URL to show it, and
  // opening that URL directly (e.g. "Open image in new tab") runs the SVG's script in the
  // MLflow origin. Other XML-based subtypes (e.g. `image/foo+xml`) are rejected too, because
  // some browsers may open them as XML documents, which can also run script.
  if (essence.startsWith('image/svg') || essence.includes('xml')) {
    return null;
  }
  return essence === 'application/pdf' || MEDIA_TYPE_ESSENCE.test(essence) ? essence : null;
}

/**
 * Returns the maximum file size (in bytes) that should be auto-rendered
 * inline for a given content type. Files exceeding this should show a
 * download link instead to prevent browser performance issues.
 *
 * Returns 0 for unknown content types (always show download link).
 */
export function getMaxRenderSize(contentType: string): number {
  const mediaType = getRenderableMediaType(contentType);
  if (!mediaType) return 0;
  if (mediaType.startsWith('image/')) return MAX_IMAGE_RENDER_BYTES;
  if (mediaType.startsWith('audio/')) return MAX_AUDIO_RENDER_BYTES;
  if (mediaType.startsWith('video/')) return MAX_VIDEO_RENDER_BYTES;
  return MAX_PDF_RENDER_BYTES;
}

/**
 * Returns true if the content exceeds the auto-render size limit for its type.
 */
export function exceedsRenderSizeLimit(contentType: string, contentLength: number): boolean {
  return contentLength > getMaxRenderSize(contentType);
}

/**
 * Returns the MIME type for a same-origin `blob:` URL that holds attachment bytes.
 *
 * Only the normalized essence of a media type the UI can render inline is used (opening
 * those blob URLs directly does not run script). Everything else is typed as
 * `application/octet-stream`, so opening the blob URL downloads the bytes instead of
 * rendering them (e.g. as an HTML document running in the MLflow origin).
 */
export function getAttachmentBlobType(contentType: string): string {
  return getRenderableMediaType(contentType) ?? 'application/octet-stream';
}

/**
 * Formats a byte count as a human-readable string (e.g., "1.5 MB").
 */
export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/**
 * Download link shown when media content exceeds the rendering size limit.
 *
 * When `url` is provided, renders a standard `<a>` download link.
 * When `onFetchDownload` is provided instead, renders a clickable link that
 * fetches the content on demand — used when the blob wasn't pre-fetched
 * because the URI's size param indicated it exceeded the render limit.
 */
export function DownloadLink({
  url,
  contentType,
  contentLength,
  filename,
  onClick,
  onFetchDownload,
}: {
  url?: string | null;
  contentType: string;
  contentLength: number;
  filename?: string;
  onClick?: (e: React.MouseEvent<HTMLAnchorElement>) => void;
  onFetchDownload?: () => Promise<void>;
}) {
  const label = (
    <FormattedMessage
      defaultMessage="Download {contentType} ({size})"
      description="Download link for media content that exceeds the rendering size limit"
      values={{ contentType, size: formatFileSize(contentLength) }}
    />
  );

  if (url) {
    // Always set `download` so that clicking saves the file instead of navigating to the URL.
    return (
      <a href={url} download={filename ?? 'attachment'} onClick={onClick}>
        {label}
      </a>
    );
  }

  if (onFetchDownload) {
    return (
      <Typography.Link
        componentId="shared.media-rendering-utils.fetch-download"
        onClick={() => void onFetchDownload().catch(() => undefined)}
      >
        {label}
      </Typography.Link>
    );
  }

  return <span>{label}</span>;
}
