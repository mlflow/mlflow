import { http, HttpResponse } from 'msw';
import { setupServer } from 'msw/node';
import { MlflowArtifactsClient } from '../../../src/clients/artifacts/mlflow';
import { parseS3Uri, S3ArtifactStore } from '../../../src/clients/artifacts/s3';
import { AuthProvider } from '../../../src/auth';
import { TraceData } from '../../../src/core/entities/trace_data';
import { TraceInfo } from '../../../src/core/entities/trace_info';

type S3Module = typeof import('@aws-sdk/client-s3');

const s3Location = 's3://my-bucket/mlflow/1/traces/tr-1/artifacts';
const traceDataKey = 'mlflow/1/traces/tr-1/artifacts/traces.json';

const authProvider: AuthProvider = {
  getHost: () => 'http://localhost:5000',
  getHeadersProvider: () => () => Promise.resolve({}),
  getDatabricksToken: () => undefined,
};

function traceInfoWithLocation(location: string): TraceInfo {
  return { traceId: 'tr-1', tags: { 'mlflow.artifactLocation': location } } as unknown as TraceInfo;
}

/**
 * A stand-in for `@aws-sdk/client-s3` that keeps objects in memory.
 */
function makeFakeS3Module() {
  const objects = new Map<string, string>();
  const clientConfigs: unknown[] = [];

  class PutObjectCommand {
    constructor(readonly input: { Bucket: string; Key: string; Body: string }) {}
  }
  class GetObjectCommand {
    constructor(readonly input: { Bucket: string; Key: string }) {}
  }
  class S3Client {
    constructor(config: unknown) {
      clientConfigs.push(config);
    }
    send(command: PutObjectCommand | GetObjectCommand) {
      const path = `${command.input.Bucket}/${command.input.Key}`;
      if (command instanceof PutObjectCommand) {
        objects.set(path, command.input.Body);
        return Promise.resolve({});
      }
      const body = objects.get(path);
      if (body === undefined) {
        return Promise.reject(
          Object.assign(new Error('The specified key does not exist.'), { name: 'NoSuchKey' }),
        );
      }
      return Promise.resolve({ Body: { transformToString: () => Promise.resolve(body) } });
    }
  }

  const module = { S3Client, PutObjectCommand, GetObjectCommand } as unknown as S3Module;
  return { module, objects, clientConfigs };
}

describe('parseS3Uri', () => {
  it.each([
    [s3Location, 'my-bucket', traceDataKey],
    ['s3://my-bucket/prefix/', 'my-bucket', 'prefix/traces.json'],
    ['s3://my-bucket', 'my-bucket', 'traces.json'],
    ['s3://my-bucket/a%20b/c d', 'my-bucket', 'a%20b/c d/traces.json'],
  ])('splits %s', (uri, bucket, key) => {
    expect(parseS3Uri(uri, 'traces.json')).toEqual({ bucket, key });
  });

  it.each(['s3:///prefix', 'gs://bucket/prefix'])('rejects %s', (uri) => {
    expect(() => parseS3Uri(uri, 'traces.json')).toThrow();
  });
});

describe('MlflowArtifactsClient with s3:// artifact locations', () => {
  const originalEndpoint = process.env.MLFLOW_S3_ENDPOINT_URL;

  afterEach(() => {
    if (originalEndpoint === undefined) {
      delete process.env.MLFLOW_S3_ENDPOINT_URL;
    } else {
      process.env.MLFLOW_S3_ENDPOINT_URL = originalEndpoint;
    }
  });

  it('writes traces.json under the artifact location and reads it back', async () => {
    delete process.env.MLFLOW_S3_ENDPOINT_URL;
    const fake = makeFakeS3Module();
    const client = new MlflowArtifactsClient({
      host: 'http://localhost:5000',
      authProvider,
      s3: new S3ArtifactStore(() => Promise.resolve(fake.module)),
    });
    const traceInfo = traceInfoWithLocation(s3Location);

    await client.uploadTraceData(traceInfo, new TraceData([]));

    expect(JSON.parse(fake.objects.get(`my-bucket/${traceDataKey}`)!)).toEqual({ spans: [] });
    const downloaded = await client.downloadTraceData(traceInfo);
    expect(downloaded).toBeInstanceOf(TraceData);
    expect(downloaded.spans).toHaveLength(0);
    // The AWS SDK resolves credentials and region through its default provider chain.
    expect(fake.clientConfigs).toEqual([{}]);
  });

  it('rejects the download when traces.json does not exist', async () => {
    const fake = makeFakeS3Module();
    const client = new MlflowArtifactsClient({
      host: 'http://localhost:5000',
      authProvider,
      s3: new S3ArtifactStore(() => Promise.resolve(fake.module)),
    });

    await expect(client.downloadTraceData(traceInfoWithLocation(s3Location))).rejects.toThrow(
      'The specified key does not exist.',
    );
  });

  it('uses MLFLOW_S3_ENDPOINT_URL with path-style addressing', async () => {
    process.env.MLFLOW_S3_ENDPOINT_URL = 'http://localhost:4566';
    const fake = makeFakeS3Module();
    const store = new S3ArtifactStore(() => Promise.resolve(fake.module));

    await store.putText(s3Location, 'traces.json', '{}');
    await store.putText(s3Location, 'traces.json', '{}');

    expect(fake.clientConfigs).toEqual([
      { endpoint: 'http://localhost:4566', forcePathStyle: true },
    ]);
  });

  it('explains how to install @aws-sdk/client-s3 when it is missing', async () => {
    const loadModule = jest
      .fn<Promise<S3Module>, []>()
      .mockRejectedValue(new Error("Cannot find module '@aws-sdk/client-s3'"));
    const client = new MlflowArtifactsClient({
      host: 'http://localhost:5000',
      authProvider,
      s3: new S3ArtifactStore(loadModule),
    });
    const traceInfo = traceInfoWithLocation(s3Location);

    await expect(client.uploadTraceData(traceInfo, new TraceData([]))).rejects.toThrow(
      'npm install @aws-sdk/client-s3',
    );
    await expect(client.downloadTraceData(traceInfo)).rejects.toThrow(
      '@aws-sdk/client-s3 is not installed',
    );
    // A failed load is not cached, so installing the package later takes effect.
    expect(loadModule).toHaveBeenCalledTimes(2);
  });
});

describe('S3ArtifactStore with the AWS SDK', () => {
  const server = setupServer();
  const savedEnv = { ...process.env };

  beforeAll(() => server.listen({ onUnhandledRequest: 'error' }));
  afterEach(() => {
    server.resetHandlers();
    process.env = { ...savedEnv };
  });
  afterAll(() => server.close());

  it('sends PutObject and GetObject requests to the configured endpoint', async () => {
    Object.assign(process.env, {
      MLFLOW_S3_ENDPOINT_URL: 'http://s3.test:4566',
      AWS_ACCESS_KEY_ID: 'test',
      AWS_SECRET_ACCESS_KEY: 'test',
      AWS_REGION: 'us-east-1',
    });
    const objects = new Map<string, string>();
    server.use(
      http.put('http://s3.test:4566/my-bucket/*', async ({ request }) => {
        expect(request.headers.get('authorization')).toMatch(/^AWS4-HMAC-SHA256 /);
        objects.set(new URL(request.url).pathname, await request.text());
        return new HttpResponse(null, { status: 200 });
      }),
      http.get('http://s3.test:4566/my-bucket/*', ({ request }) => {
        const body = objects.get(new URL(request.url).pathname);
        return body === undefined
          ? new HttpResponse(null, { status: 404 })
          : new HttpResponse(body, { status: 200 });
      }),
    );
    // Jest runs tests as CommonJS without native dynamic import support.
    const store = new S3ArtifactStore(() =>
      Promise.resolve(jest.requireActual<S3Module>('@aws-sdk/client-s3')),
    );

    await store.putText(s3Location, 'traces.json', '{"spans":[]}');

    expect([...objects.keys()]).toEqual([`/my-bucket/${traceDataKey}`]);
    await expect(store.getText(s3Location, 'traces.json')).resolves.toBe('{"spans":[]}');
  });
});
