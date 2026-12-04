import {
  areSpansInTrackingStore,
  formatNoSpanDataMessage,
  formatSpansNotStoredMessage,
  getS3TraceArtifactLocation,
  getUnwritableTraceArtifactLocation,
} from '../../../src/clients/artifacts';
import { TraceInfo } from '../../../src/core/entities/trace_info';

function traceInfoWithLocation(location?: string): TraceInfo {
  return {
    tags: location === undefined ? {} : { 'mlflow.artifactLocation': location },
  } as unknown as TraceInfo;
}

describe('getUnwritableTraceArtifactLocation', () => {
  it.each([
    'gs://bucket/mlflow/1/traces/tr-1/artifacts',
    'wasbs://container@account.blob.core.windows.net/1/traces/tr-1/artifacts',
    // Only the synchronous exporter writes s3:// locations, and it checks for them first.
    's3://bucket/mlflow/1/traces/tr-1/artifacts',
  ])('returns %s for a non-Databricks tracking URI', (location) => {
    expect(
      getUnwritableTraceArtifactLocation('http://localhost:5000', traceInfoWithLocation(location)),
    ).toBe(location);
  });

  it.each([
    'mlflow-artifacts:/1/traces/tr-1/artifacts',
    'mlflow-artifacts://host:5000/1/traces/tr-1/artifacts',
    '/tmp/mlruns/1/traces/tr-1/artifacts',
    'file:///tmp/mlruns/1/traces/tr-1/artifacts',
    'C:\\mlruns\\1\\traces\\tr-1\\artifacts',
  ])('returns undefined for writable location %s', (location) => {
    expect(
      getUnwritableTraceArtifactLocation('http://localhost:5000', traceInfoWithLocation(location)),
    ).toBeUndefined();
  });

  it('returns undefined when the trace has no artifact location', () => {
    expect(
      getUnwritableTraceArtifactLocation('http://localhost:5000', traceInfoWithLocation()),
    ).toBeUndefined();
  });

  it('returns undefined for Databricks tracking URIs', () => {
    expect(
      getUnwritableTraceArtifactLocation(
        'databricks',
        traceInfoWithLocation('s3://bucket/mlflow/1/traces/tr-1/artifacts'),
      ),
    ).toBeUndefined();
  });
});

describe('getS3TraceArtifactLocation', () => {
  it('returns s3:// locations for a non-Databricks tracking URI', () => {
    const location = 's3://bucket/mlflow/1/traces/tr-1/artifacts';
    expect(
      getS3TraceArtifactLocation('http://localhost:5000', traceInfoWithLocation(location)),
    ).toBe(location);
  });

  it.each([
    'gs://bucket/mlflow/1/traces/tr-1/artifacts',
    'mlflow-artifacts:/1/traces/tr-1/artifacts',
    '/tmp/mlruns/1/traces/tr-1/artifacts',
  ])('returns undefined for %s', (location) => {
    expect(
      getS3TraceArtifactLocation('http://localhost:5000', traceInfoWithLocation(location)),
    ).toBeUndefined();
  });

  it('returns undefined when the trace has no artifact location', () => {
    expect(
      getS3TraceArtifactLocation('http://localhost:5000', traceInfoWithLocation()),
    ).toBeUndefined();
  });

  it('returns undefined for Databricks tracking URIs', () => {
    expect(
      getS3TraceArtifactLocation(
        'databricks',
        traceInfoWithLocation('s3://bucket/mlflow/1/traces/tr-1/artifacts'),
      ),
    ).toBeUndefined();
  });
});

describe('areSpansInTrackingStore', () => {
  function traceInfoWithSpansLocation(spansLocation?: string): TraceInfo {
    return {
      tags: spansLocation === undefined ? {} : { 'mlflow.trace.spansLocation': spansLocation },
    } as unknown as TraceInfo;
  }

  it('is true when the tag is TRACKING_STORE', () => {
    expect(areSpansInTrackingStore(traceInfoWithSpansLocation('TRACKING_STORE'))).toBe(true);
  });

  it.each(['ARTIFACT_REPO', 'ARCHIVE_REPO', undefined])('is false for %s', (spansLocation) => {
    expect(areSpansInTrackingStore(traceInfoWithSpansLocation(spansLocation))).toBe(false);
  });
});

describe('formatSpansNotStoredMessage', () => {
  it('names the tag and the artifact location', () => {
    expect(formatSpansNotStoredMessage('tr-1', 's3://b/p', 'the spans were not sent')).toBe(
      "Spans of trace tr-1 were not stored: the tracking server keeps this trace's spans in " +
        'the tracking store (mlflow.trace.spansLocation=TRACKING_STORE), so the SDK did not ' +
        'write trace data to the artifact location "s3://b/p", and the spans were not sent.',
    );
  });
});

describe('formatNoSpanDataMessage', () => {
  it('names the unsupported location', () => {
    expect(formatNoSpanDataMessage('tr-1', 'gs://b/p', 'the spans were not sent')).toBe(
      'Trace tr-1 has no span data: the SDK cannot write trace data to the artifact location ' +
        '"gs://b/p" (it supports only local paths and mlflow-artifacts: URIs, and s3: URIs ' +
        'when background trace logging is off), ' +
        'and the spans were not sent.',
    );
  });

  it('names the upload error', () => {
    expect(
      formatNoSpanDataMessage('tr-1', 's3://b/p', 'the spans were not sent', 'AccessDenied: no'),
    ).toBe(
      'Trace tr-1 has no span data: writing trace data to the artifact location "s3://b/p" ' +
        'failed (AccessDenied: no), and the spans were not sent.',
    );
  });
});
