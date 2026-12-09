import { getUnwritableTraceArtifactLocation } from '../../../src/clients/artifacts';
import { TraceInfo } from '../../../src/core/entities/trace_info';

function traceInfoWithLocation(location?: string): TraceInfo {
  return {
    tags: location === undefined ? {} : { 'mlflow.artifactLocation': location },
  } as unknown as TraceInfo;
}

describe('getUnwritableTraceArtifactLocation', () => {
  it.each([
    's3://bucket/mlflow/1/traces/tr-1/artifacts',
    'gs://bucket/mlflow/1/traces/tr-1/artifacts',
    'wasbs://container@account.blob.core.windows.net/1/traces/tr-1/artifacts',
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
