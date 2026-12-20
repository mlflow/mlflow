// The server decodes the request path before routing, so an encoded `/` would still split the
// ID into several segments, and browsers resolve `.` and `..` segments before sending the request.
// Generated logged model IDs never contain these, so refuse them instead of building the URL.
export const encodeLoggedModelIdPathSegment = (loggedModelId: string): string => {
  if (loggedModelId.includes('/') || loggedModelId === '.' || loggedModelId === '..') {
    throw new Error(`Invalid logged model ID: ${JSON.stringify(loggedModelId)}`);
  }
  return encodeURIComponent(loggedModelId);
};
