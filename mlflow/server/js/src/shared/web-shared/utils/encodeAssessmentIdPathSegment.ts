// The server decodes the request path before routing, so an encoded `/` would still split the
// ID into several segments, and browsers resolve `.` and `..` segments before sending the request.
// Generated assessment IDs never contain these, so refuse them instead of building the URL.
export const encodeAssessmentIdPathSegment = (assessmentId: string): string => {
  if (assessmentId.includes('/') || assessmentId === '.' || assessmentId === '..') {
    throw new Error(`Invalid assessment ID: ${JSON.stringify(assessmentId)}`);
  }
  return encodeURIComponent(assessmentId);
};
