const ALLOWED_URL_SCHEMES = new Set(['http', 'https', 'mailto']);

/**
 * Where a router `Link` points instead when its `to` is refused by `isAllowedLinkTarget`.
 */
export const REFUSED_LINK_TARGET_FALLBACK = '/';

/**
 * The router renders a `to` string that starts with a scheme verbatim as the anchor's `href`, so only
 * `http:`, `https:` and `mailto:` URLs are accepted; paths and relative paths are always accepted.
 * Browsers drop tabs and newlines anywhere in a URL and skip leading spaces and control characters
 * before reading its scheme, so the check does the same.
 */
export const isAllowedLinkTarget = (to: string): boolean => {
  // eslint-disable-next-line no-control-regex
  const normalized = to.replace(/[\t\n\r]/g, '').replace(/^[\u0000- ]+/, '');
  const scheme = /^([a-zA-Z][a-zA-Z\d+\-.]*):/.exec(normalized)?.[1];
  return scheme === undefined || ALLOWED_URL_SCHEMES.has(scheme.toLowerCase());
};
