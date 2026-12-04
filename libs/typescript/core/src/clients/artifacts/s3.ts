import type { S3Client, S3ClientConfig } from '@aws-sdk/client-s3';
import { getDefaultTimeout } from '../utils';

type S3Module = typeof import('@aws-sdk/client-s3');

/**
 * Load the optional peer dependency. The `.catch()` sits directly on the `import()` so that
 * bundlers such as esbuild leave a missing module to fail at runtime, instead of failing the
 * build of applications that do not use S3.
 */
function importS3Module(): Promise<S3Module> {
  return import('@aws-sdk/client-s3').catch((error: unknown) => {
    throw error;
  });
}

/**
 * Reads and writes files under `s3://` artifact locations with the AWS SDK for JavaScript.
 *
 * Follows Python's `S3ArtifactRepository`: credentials and region come from the AWS SDK
 * default provider chain (plus `AWS_DEFAULT_REGION`, which boto3 reads), and
 * `MLFLOW_S3_ENDPOINT_URL` points the client at S3-compatible storage. The other
 * `MLFLOW_S3_*` options of the Python SDK are not supported.
 * `@aws-sdk/client-s3` is an optional peer dependency that is loaded on first use.
 */
export class S3ArtifactStore {
  private readonly loadModule: () => Promise<S3Module>;
  private modulePromise: Promise<S3Module> | undefined;
  private readonly clients = new Map<string, Promise<S3Client>>();

  constructor(loadModule: () => Promise<S3Module> = importS3Module) {
    this.loadModule = loadModule;
  }

  /**
   * `endpointUrl` stands in for `MLFLOW_S3_ENDPOINT_URL` of the current process. An empty
   * string selects the default AWS endpoint.
   */
  async putText(
    artifactUri: string,
    fileName: string,
    body: string,
    endpointUrl?: string,
  ): Promise<void> {
    const { s3, client } = await this.getClient(endpointUrl);
    const { bucket, key } = parseS3Uri(artifactUri, fileName);
    const command = new s3.PutObjectCommand({
      Bucket: bucket,
      Key: key,
      Body: body,
      ContentType: 'application/json',
    });
    await withS3ErrorContext('write', bucket, key, (abortSignal) =>
      client.send(command, { abortSignal }),
    );
  }

  async getText(artifactUri: string, fileName: string): Promise<string> {
    const { s3, client } = await this.getClient();
    const { bucket, key } = parseS3Uri(artifactUri, fileName);
    const command = new s3.GetObjectCommand({ Bucket: bucket, Key: key });
    return await withS3ErrorContext('read', bucket, key, async (abortSignal) => {
      const response = await client.send(command, { abortSignal });
      if (!response.Body) {
        throw new Error('the object has no body');
      }
      return await response.Body.transformToString('utf-8');
    });
  }

  private async getClient(endpointUrl?: string): Promise<{ s3: S3Module; client: S3Client }> {
    const s3 = await this.getModule();
    const endpoint = (endpointUrl ?? process.env.MLFLOW_S3_ENDPOINT_URL) || undefined;
    const cacheKey = endpoint ?? '';
    // Cache the pending client so that concurrent requests share one connection pool.
    let client = this.clients.get(cacheKey);
    if (!client) {
      client = createClient(s3, endpoint);
      this.clients.set(cacheKey, client);
      client.catch(() => this.clients.delete(cacheKey));
    }
    return { s3, client: await client };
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
 *
 * The request, including the AWS SDK's retries, is aborted after the timeout of the SDK's
 * other HTTP calls (`MLFLOW_HTTP_REQUEST_TIMEOUT`). The AWS SDK sets no timeout by default,
 * so an unresponsive endpoint would otherwise block the export.
 */
async function withS3ErrorContext<T>(
  operation: 'read' | 'write',
  bucket: string,
  key: string,
  request: (abortSignal: AbortSignal) => Promise<T>,
): Promise<T> {
  const timeoutMs = getDefaultTimeout();
  const controller = new AbortController();
  let timeoutId: NodeJS.Timeout | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timeoutId = setTimeout(() => {
      reject(new Error(`Request timeout after ${timeoutMs}ms`));
      controller.abort();
    }, timeoutMs);
  });
  try {
    return await Promise.race([request(controller.signal), timeout]);
  } catch (error) {
    throw new Error(`Failed to ${operation} s3://${bucket}/${key}: ${describeError(error)}`, {
      cause: error,
    });
  } finally {
    clearTimeout(timeoutId);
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

async function createClient(s3: S3Module, endpoint: string | undefined): Promise<S3Client> {
  // Like boto3 with a custom `endpoint_url`, address buckets by path so that
  // S3-compatible stores (MinIO, LocalStack, ...) work without wildcard DNS.
  const config: S3ClientConfig = {
    // Like boto3, retry against the bucket's region when S3 answers with a 301 redirect.
    followRegionRedirects: true,
    ...(endpoint ? { endpoint, forcePathStyle: true } : {}),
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
 * Split `s3://bucket/prefix` into the bucket and the key of `fileName` under the prefix.
 *
 * Returns the key that Python's `S3ArtifactRepository` uses for the same URI, so that both
 * SDKs read and write one object. Like `urllib.parse.urlparse`, the bucket ends at the first
 * `/`, `?` or `#` and the prefix at the first `?` or `#`. One leading `/` of the prefix is
 * dropped, and `fileName` is appended as `posixpath.join` does.
 */
export function parseS3Uri(artifactUri: string, fileName: string): { bucket: string; key: string } {
  const match = /^s3:\/\/([^/?#]*)([^?#]*)/i.exec(artifactUri);
  if (!match) {
    throw new Error(`Expected s3:// URI, got ${artifactUri}`);
  }
  const [, bucket, path] = match;
  if (!bucket) {
    throw new Error(`Missing bucket name in S3 URI: ${artifactUri}`);
  }
  const prefix = path.startsWith('/') ? path.slice(1) : path;
  const separator = prefix === '' || prefix.endsWith('/') ? '' : '/';
  return { bucket, key: `${prefix}${separator}${fileName}` };
}
