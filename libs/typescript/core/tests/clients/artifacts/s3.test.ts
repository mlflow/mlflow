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
function makeFakeS3Module(sendError?: unknown) {
  const objects = new Map<string, string>();
  const clientConfigs: unknown[] = [];
  const destroyed: unknown[] = [];

  class PutObjectCommand {
    constructor(readonly input: { Bucket: string; Key: string; Body: string }) {}
  }
  class GetObjectCommand {
    constructor(readonly input: { Bucket: string; Key: string }) {}
  }
  class S3Client {
    readonly config: { region: () => Promise<string> };
    constructor(readonly input: { region?: string }) {
      clientConfigs.push(input);
      // Stands in for the AWS SDK's region resolution, here from AWS_REGION only.
      const region = input.region ?? process.env.AWS_REGION;
      this.config = {
        region: () =>
          region ? Promise.resolve(region) : Promise.reject(new Error('Region is missing')),
      };
    }
    destroy() {
      destroyed.push(this.input);
    }
    send(command: PutObjectCommand | GetObjectCommand) {
      if (sendError !== undefined) {
        return Promise.reject(sendError);
      }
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
  return { module, objects, clientConfigs, destroyed };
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
  const savedEnv = { ...process.env };

  beforeEach(() => {
    delete process.env.MLFLOW_S3_ENDPOINT_URL;
    delete process.env.AWS_REGION;
    delete process.env.AWS_DEFAULT_REGION;
    delete process.env.MLFLOW_S3_IGNORE_TLS;
  });

  afterEach(() => {
    process.env = { ...savedEnv };
  });

  it('writes traces.json under the artifact location and reads it back', async () => {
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
    // No region is configured, so the client signs with us-east-1 as boto3 does.
    expect(fake.clientConfigs).toEqual([
      { followRegionRedirects: true },
      { followRegionRedirects: true, region: 'us-east-1' },
    ]);
    expect(fake.destroyed).toHaveLength(1);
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

    // No region is configured, so the client signs with us-east-1 as boto3 does.
    expect(fake.clientConfigs).toEqual([
      { followRegionRedirects: true, endpoint: 'http://localhost:4566', forcePathStyle: true },
      {
        followRegionRedirects: true,
        endpoint: 'http://localhost:4566',
        forcePathStyle: true,
        region: 'us-east-1',
      },
    ]);
    expect(fake.destroyed).toHaveLength(1);
  });

  it('keeps the region that the AWS SDK resolves for a custom endpoint', async () => {
    process.env.MLFLOW_S3_ENDPOINT_URL = 'http://localhost:4566';
    process.env.AWS_REGION = 'eu-west-1';
    const fake = makeFakeS3Module();

    await new S3ArtifactStore(() => Promise.resolve(fake.module)).putText(
      s3Location,
      'traces.json',
      '{}',
    );

    expect(fake.clientConfigs).toEqual([
      {
        followRegionRedirects: true,
        endpoint: 'http://localhost:4566',
        forcePathStyle: true,
        region: 'eu-west-1',
      },
    ]);
  });

  it('reads the region from AWS_DEFAULT_REGION like boto3', async () => {
    process.env.AWS_DEFAULT_REGION = 'ap-south-1';
    const fake = makeFakeS3Module();

    await new S3ArtifactStore(() => Promise.resolve(fake.module)).putText(
      s3Location,
      'traces.json',
      '{}',
    );

    expect(fake.clientConfigs).toEqual([{ followRegionRedirects: true, region: 'ap-south-1' }]);
  });

  it.each(['true', '1'])(
    'skips TLS certificate verification when MLFLOW_S3_IGNORE_TLS is %s',
    async (value) => {
      process.env.AWS_REGION = 'us-east-1';
      process.env.MLFLOW_S3_IGNORE_TLS = value;
      const fake = makeFakeS3Module();

      await new S3ArtifactStore(() => Promise.resolve(fake.module)).putText(
        s3Location,
        'traces.json',
        '{}',
      );

      expect(fake.clientConfigs).toEqual([
        {
          followRegionRedirects: true,
          requestHandler: { httpsAgent: { rejectUnauthorized: false } },
          region: 'us-east-1',
        },
      ]);
    },
  );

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

  it('names the S3 object and the nested causes of an AggregateError', async () => {
    // Node raises an AggregateError with an empty message when every address of a host
    // such as localhost refuses the connection.
    const connectionError = Object.assign(new Error(''), {
      name: 'AggregateError',
      errors: [
        new Error('connect ECONNREFUSED ::1:5999'),
        new Error('connect ECONNREFUSED 127.0.0.1:5999'),
      ],
    });
    const fake = makeFakeS3Module(connectionError);
    const client = new MlflowArtifactsClient({
      host: 'http://localhost:5000',
      authProvider,
      s3: new S3ArtifactStore(() => Promise.resolve(fake.module)),
    });
    const traceInfo = traceInfoWithLocation(s3Location);
    const causes = 'connect ECONNREFUSED ::1:5999; connect ECONNREFUSED 127.0.0.1:5999';

    await expect(client.uploadTraceData(traceInfo, new TraceData([]))).rejects.toThrow(
      `Failed to write s3://my-bucket/${traceDataKey}: ${causes}`,
    );
    const downloadError = await client.downloadTraceData(traceInfo).catch((e: unknown) => e);
    expect(downloadError).toBeInstanceOf(Error);
    expect((downloadError as Error).message).toBe(
      `Failed to read s3://my-bucket/${traceDataKey}: ${causes}`,
    );
    expect((downloadError as Error).cause).toBe(connectionError);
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

  it.each([
    ['AWS_REGION', { AWS_REGION: 'us-east-1' }],
    ['AWS_DEFAULT_REGION', { AWS_DEFAULT_REGION: 'us-east-1' }],
    ['no region', {}],
  ])(
    'sends PutObject and GetObject requests to the configured endpoint with %s',
    async (_, region) => {
      delete process.env.AWS_REGION;
      delete process.env.AWS_DEFAULT_REGION;
      Object.assign(process.env, {
        MLFLOW_S3_ENDPOINT_URL: 'http://s3.test:4566',
        AWS_ACCESS_KEY_ID: 'test',
        AWS_SECRET_ACCESS_KEY: 'test',
        // Keep a developer's shared AWS config and EC2 instance metadata from supplying a region.
        AWS_CONFIG_FILE: '/nonexistent/aws-config',
        AWS_SHARED_CREDENTIALS_FILE: '/nonexistent/aws-credentials',
        AWS_EC2_METADATA_DISABLED: 'true',
        ...region,
      });
      const objects = new Map<string, string>();
      server.use(
        http.put('http://s3.test:4566/my-bucket/*', async ({ request }) => {
          expect(request.headers.get('authorization')).toMatch(
            /^AWS4-HMAC-SHA256 Credential=test\/\d+\/us-east-1\/s3\//,
          );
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
    },
  );

  it('falls back to us-east-1 without a region and follows redirects to the bucket region', async () => {
    delete process.env.MLFLOW_S3_ENDPOINT_URL;
    delete process.env.AWS_REGION;
    delete process.env.AWS_DEFAULT_REGION;
    Object.assign(process.env, {
      AWS_ACCESS_KEY_ID: 'test',
      AWS_SECRET_ACCESS_KEY: 'test',
      AWS_CONFIG_FILE: '/nonexistent/aws-config',
      AWS_SHARED_CREDENTIALS_FILE: '/nonexistent/aws-credentials',
      AWS_EC2_METADATA_DISABLED: 'true',
    });
    const requests: string[] = [];
    const objects = new Map<string, string>();
    const signingRegion = (request: Request) =>
      /Credential=test\/\d+\/([^/]+)\/s3\//.exec(request.headers.get('authorization') ?? '')?.[1];
    // The bucket lives in eu-west-1, so S3 in us-east-1 answers with a 301 redirect.
    const redirect = () =>
      new HttpResponse(
        '<?xml version="1.0" encoding="UTF-8"?><Error><Code>PermanentRedirect</Code>' +
          '<Message>Use the bucket region.</Message></Error>',
        { status: 301, headers: { 'x-amz-bucket-region': 'eu-west-1' } },
      );
    server.use(
      http.put('https://:host/*', async ({ request }) => {
        const url = new URL(request.url);
        requests.push(`PUT ${url.host} ${signingRegion(request)}`);
        if (!url.host.includes('eu-west-1')) {
          return redirect();
        }
        objects.set(url.pathname, await request.text());
        return new HttpResponse(null, { status: 200 });
      }),
      http.get('https://:host/*', ({ request }) => {
        const url = new URL(request.url);
        requests.push(`GET ${url.host} ${signingRegion(request)}`);
        if (!url.host.includes('eu-west-1')) {
          return redirect();
        }
        const body = objects.get(url.pathname);
        return body === undefined
          ? new HttpResponse(null, { status: 404 })
          : new HttpResponse(body, { status: 200 });
      }),
    );
    const store = new S3ArtifactStore(() =>
      Promise.resolve(jest.requireActual<S3Module>('@aws-sdk/client-s3')),
    );

    await store.putText(s3Location, 'traces.json', '{"spans":[]}');
    await expect(store.getText(s3Location, 'traces.json')).resolves.toBe('{"spans":[]}');

    expect(requests).toEqual([
      'PUT my-bucket.s3.us-east-1.amazonaws.com us-east-1',
      'PUT my-bucket.s3.eu-west-1.amazonaws.com eu-west-1',
      'GET my-bucket.s3.us-east-1.amazonaws.com us-east-1',
      'GET my-bucket.s3.eu-west-1.amazonaws.com eu-west-1',
    ]);
  });

  it('applies MLFLOW_S3_EXPECTED_BUCKET_OWNER and MLFLOW_S3_UPLOAD_EXTRA_ARGS like Python', async () => {
    delete process.env.AWS_DEFAULT_REGION;
    Object.assign(process.env, {
      MLFLOW_S3_ENDPOINT_URL: 'http://s3.test:4566',
      AWS_REGION: 'us-east-1',
      AWS_ACCESS_KEY_ID: 'test',
      AWS_SECRET_ACCESS_KEY: 'test',
      MLFLOW_S3_EXPECTED_BUCKET_OWNER: '123456789012',
      MLFLOW_S3_UPLOAD_EXTRA_ARGS: JSON.stringify({
        ServerSideEncryption: 'aws:kms',
        SSEKMSKeyId: 'my-key',
        RequestPayer: 'requester',
      }),
    });
    const headers: Record<string, Record<string, string | null>> = {};
    const pick = (request: Request) =>
      Object.fromEntries(
        [
          'x-amz-expected-bucket-owner',
          'x-amz-server-side-encryption',
          'x-amz-server-side-encryption-aws-kms-key-id',
          'x-amz-request-payer',
        ].map((name) => [name, request.headers.get(name)]),
      );
    server.use(
      http.put('http://s3.test:4566/my-bucket/*', ({ request }) => {
        headers.put = pick(request);
        return new HttpResponse(null, { status: 200 });
      }),
      http.get('http://s3.test:4566/my-bucket/*', ({ request }) => {
        headers.get = pick(request);
        return new HttpResponse('{"spans":[]}', { status: 200 });
      }),
    );
    const store = new S3ArtifactStore(() =>
      Promise.resolve(jest.requireActual<S3Module>('@aws-sdk/client-s3')),
    );

    await store.putText(s3Location, 'traces.json', '{"spans":[]}');
    await store.getText(s3Location, 'traces.json');

    expect(headers).toEqual({
      put: {
        'x-amz-expected-bucket-owner': '123456789012',
        'x-amz-server-side-encryption': 'aws:kms',
        'x-amz-server-side-encryption-aws-kms-key-id': 'my-key',
        'x-amz-request-payer': 'requester',
      },
      // Only the encryption-key and requester-pays arguments apply to downloads.
      get: {
        'x-amz-expected-bucket-owner': '123456789012',
        'x-amz-server-side-encryption': null,
        'x-amz-server-side-encryption-aws-kms-key-id': null,
        'x-amz-request-payer': 'requester',
      },
    });
  });

  it('keeps MLFLOW_S3_UPLOAD_EXTRA_ARGS from overriding the bucket, key and body', async () => {
    delete process.env.AWS_DEFAULT_REGION;
    Object.assign(process.env, {
      MLFLOW_S3_ENDPOINT_URL: 'http://s3.test:4566',
      AWS_REGION: 'us-east-1',
      AWS_ACCESS_KEY_ID: 'test',
      AWS_SECRET_ACCESS_KEY: 'test',
      MLFLOW_S3_UPLOAD_EXTRA_ARGS: JSON.stringify({
        Bucket: 'other-bucket',
        Key: 'elsewhere/x.json',
        Body: 'overridden',
      }),
    });
    const objects = new Map<string, string>();
    server.use(
      http.put('http://s3.test:4566/*', async ({ request }) => {
        objects.set(new URL(request.url).pathname, await request.text());
        return new HttpResponse(null, { status: 200 });
      }),
    );
    const store = new S3ArtifactStore(() =>
      Promise.resolve(jest.requireActual<S3Module>('@aws-sdk/client-s3')),
    );

    await store.putText(s3Location, 'traces.json', '{"spans":[]}');

    expect(Object.fromEntries(objects)).toEqual({ [`/my-bucket/${traceDataKey}`]: '{"spans":[]}' });
  });

  it('rejects MLFLOW_S3_UPLOAD_EXTRA_ARGS that is not a JSON object', async () => {
    process.env.AWS_REGION = 'us-east-1';
    process.env.MLFLOW_S3_UPLOAD_EXTRA_ARGS = '["AES256"]';
    const store = new S3ArtifactStore(() =>
      Promise.resolve(jest.requireActual<S3Module>('@aws-sdk/client-s3')),
    );

    await expect(store.putText(s3Location, 'traces.json', '{}')).rejects.toThrow(
      'MLFLOW_S3_UPLOAD_EXTRA_ARGS must be a JSON object',
    );
  });
});
