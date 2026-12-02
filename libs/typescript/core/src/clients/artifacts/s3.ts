import type { S3Client, S3ClientConfig } from '@aws-sdk/client-s3';

type S3Module = typeof import('@aws-sdk/client-s3');

/**
 * Reads and writes files under `s3://` artifact locations with the AWS SDK for JavaScript.
 *
 * Equivalent to Python's `S3ArtifactRepository`: credentials and region come from the AWS SDK
 * default provider chain (plus `AWS_DEFAULT_REGION`, which boto3 reads),
 * `MLFLOW_S3_ENDPOINT_URL` points the client at S3-compatible storage, and
 * `MLFLOW_S3_IGNORE_TLS` disables certificate verification, and
 * `MLFLOW_S3_EXPECTED_BUCKET_OWNER` and `MLFLOW_S3_UPLOAD_EXTRA_ARGS` apply to requests.
 * `@aws-sdk/client-s3` is an optional peer dependency that is loaded on first use.
 */
export class S3ArtifactStore {
  private readonly loadModule: () => Promise<S3Module>;
  private modulePromise: Promise<S3Module> | undefined;
  private readonly clients = new Map<string, S3Client>();

  constructor(loadModule: () => Promise<S3Module> = () => import('@aws-sdk/client-s3')) {
    this.loadModule = loadModule;
  }

  async putText(artifactUri: string, fileName: string, body: string): Promise<void> {
    const { s3, client } = await this.getClient();
    const { bucket, key } = parseS3Uri(artifactUri, fileName);
    const command = new s3.PutObjectCommand({
      ContentType: 'application/json',
      ...getBucketOwnerParams(),
      ...getUploadExtraArgs(),
      // After the extra arguments so that they cannot redirect the upload.
      Bucket: bucket,
      Key: key,
      Body: body,
    });
    await withS3ErrorContext('write', bucket, key, () => client.send(command));
  }

  async getText(artifactUri: string, fileName: string): Promise<string> {
    const { s3, client } = await this.getClient();
    const { bucket, key } = parseS3Uri(artifactUri, fileName);
    const command = new s3.GetObjectCommand({
      Bucket: bucket,
      Key: key,
      ...getDownloadExtraArgs(),
      ...getBucketOwnerParams(),
    });
    return await withS3ErrorContext('read', bucket, key, async () => {
      const response = await client.send(command);
      if (!response.Body) {
        throw new Error('the object has no body');
      }
      return await response.Body.transformToString('utf-8');
    });
  }

  private async getClient(): Promise<{ s3: S3Module; client: S3Client }> {
    const s3 = await this.getModule();
    const endpoint = process.env.MLFLOW_S3_ENDPOINT_URL || undefined;
    const ignoreTls = ['true', '1'].includes(
      process.env.MLFLOW_S3_IGNORE_TLS?.trim().toLowerCase() ?? '',
    );
    const cacheKey = `${ignoreTls}:${endpoint ?? ''}`;
    let client = this.clients.get(cacheKey);
    if (!client) {
      client = await createClient(s3, endpoint, ignoreTls);
      this.clients.set(cacheKey, client);
    }
    return { s3, client };
  }

  private getModule(): Promise<S3Module> {
    this.modulePromise ??= this.loadModule().catch((error: unknown) => {
      this.modulePromise = undefined;
      throw new Error(
        '@aws-sdk/client-s3 is not installed. It is required to read and write trace data ' +
          'at s3:// artifact locations. Install it with: npm install @aws-sdk/client-s3 ' +
          `(${error instanceof Error ? error.message : String(error)})`,
      );
    });
    return this.modulePromise;
  }
}

/**
 * Run an S3 request and name the object and the cause in its error. Errors from the AWS SDK
 * can have an empty message, e.g. the `AggregateError` that Node raises when every address of
 * a host such as `localhost` refuses the connection.
 */
async function withS3ErrorContext<T>(
  operation: 'read' | 'write',
  bucket: string,
  key: string,
  request: () => Promise<T>,
): Promise<T> {
  try {
    return await request();
  } catch (error) {
    throw new Error(`Failed to ${operation} s3://${bucket}/${key}: ${describeError(error)}`, {
      cause: error,
    });
  }
}

function describeError(error: unknown): string {
  if (error instanceof Error) {
    const nested: unknown = (error as { errors?: unknown }).errors;
    if (Array.isArray(nested) && nested.length > 0) {
      return nested.map(describeError).join('; ');
    }
    return error.message || (error as NodeJS.ErrnoException).code || error.name;
  }
  return String(error);
}

function getBucketOwnerParams(): { ExpectedBucketOwner?: string } {
  const owner = process.env.MLFLOW_S3_EXPECTED_BUCKET_OWNER;
  return owner ? { ExpectedBucketOwner: owner } : {};
}

/**
 * Parse `MLFLOW_S3_UPLOAD_EXTRA_ARGS`, a JSON object of PutObject parameters such as
 * `{"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": "..."}`, as Python's
 * `S3ArtifactRepository` does. boto3's `ExtraArgs` and the AWS SDK for JavaScript share the
 * PutObject parameter names.
 */
function getUploadExtraArgs(): Record<string, unknown> {
  const raw = process.env.MLFLOW_S3_UPLOAD_EXTRA_ARGS;
  if (!raw) {
    return {};
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (error) {
    throw new Error(
      `MLFLOW_S3_UPLOAD_EXTRA_ARGS must be a JSON object: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('MLFLOW_S3_UPLOAD_EXTRA_ARGS must be a JSON object');
  }
  return parsed as Record<string, unknown>;
}

// The upload arguments that GetObject also needs, matching Python's `S3ArtifactRepository`.
const DOWNLOAD_EXTRA_ARG_NAMES = [
  'SSECustomerAlgorithm',
  'SSECustomerKey',
  'SSECustomerKeyMD5',
  'RequestPayer',
];

function getDownloadExtraArgs(): Record<string, unknown> {
  const uploadArgs = getUploadExtraArgs();
  return Object.fromEntries(
    DOWNLOAD_EXTRA_ARG_NAMES.filter((name) => name in uploadArgs).map((name) => [
      name,
      uploadArgs[name],
    ]),
  );
}

async function createClient(
  s3: S3Module,
  endpoint: string | undefined,
  ignoreTls: boolean,
): Promise<S3Client> {
  // Like boto3 with a custom `endpoint_url`, address buckets by path so that
  // S3-compatible stores (MinIO, LocalStack, ...) work without wildcard DNS.
  const config: S3ClientConfig = {
    // Like boto3, retry against the bucket's region when S3 answers with a 301 redirect.
    followRegionRedirects: true,
    ...(endpoint ? { endpoint, forcePathStyle: true } : {}),
    // Like Python's `verify=False`, skip certificate verification, e.g. for self-signed MinIO.
    ...(ignoreTls ? { requestHandler: { httpsAgent: { rejectUnauthorized: false } } } : {}),
  };
  // The AWS SDK for JavaScript reads `AWS_REGION` but, unlike boto3, not `AWS_DEFAULT_REGION`.
  const region = process.env.AWS_REGION || process.env.AWS_DEFAULT_REGION;
  if (region) {
    return new s3.S3Client({ ...config, region });
  }
  const client = new s3.S3Client(config);
  try {
    await client.config.region();
  } catch {
    // Like boto3, fall back to `us-east-1` when no region is configured. On AWS, region
    // redirects then reach buckets in other regions; S3-compatible stores usually ignore
    // the signing region.
    client.destroy();
    return new s3.S3Client({ ...config, region: 'us-east-1' });
  }
  return client;
}

/**
 * Split `s3://bucket/prefix` into the bucket and the key of `fileName` under the prefix,
 * matching Python's `S3ArtifactRepository` layout.
 */
export function parseS3Uri(artifactUri: string, fileName: string): { bucket: string; key: string } {
  const match = /^s3:\/\/([^/]*)(.*)$/i.exec(artifactUri);
  if (!match) {
    throw new Error(`Expected s3:// URI, got ${artifactUri}`);
  }
  const [, bucket, path] = match;
  if (!bucket) {
    throw new Error(`Missing bucket name in S3 URI: ${artifactUri}`);
  }
  const prefix = path.replace(/^\/+/, '').replace(/\/+$/, '');
  return { bucket, key: prefix ? `${prefix}/${fileName}` : fileName };
}
