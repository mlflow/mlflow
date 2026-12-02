import type { S3Client } from '@aws-sdk/client-s3';

type S3Module = typeof import('@aws-sdk/client-s3');

/**
 * Reads and writes files under `s3://` artifact locations with the AWS SDK for JavaScript.
 *
 * Equivalent to Python's `S3ArtifactRepository`: credentials and region come from the AWS SDK
 * default provider chain, and `MLFLOW_S3_ENDPOINT_URL` points the client at S3-compatible
 * storage. `@aws-sdk/client-s3` is an optional peer dependency that is loaded on first use.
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
    await client.send(
      new s3.PutObjectCommand({
        Bucket: bucket,
        Key: key,
        Body: body,
        ContentType: 'application/json',
      }),
    );
  }

  async getText(artifactUri: string, fileName: string): Promise<string> {
    const { s3, client } = await this.getClient();
    const { bucket, key } = parseS3Uri(artifactUri, fileName);
    const response = await client.send(new s3.GetObjectCommand({ Bucket: bucket, Key: key }));
    if (!response.Body) {
      throw new Error(`S3 object s3://${bucket}/${key} has no body`);
    }
    return await response.Body.transformToString('utf-8');
  }

  private async getClient(): Promise<{ s3: S3Module; client: S3Client }> {
    const s3 = await this.getModule();
    const endpoint = process.env.MLFLOW_S3_ENDPOINT_URL || undefined;
    const cacheKey = endpoint ?? '';
    let client = this.clients.get(cacheKey);
    if (!client) {
      // Like boto3 with a custom `endpoint_url`, address buckets by path so that
      // S3-compatible stores (MinIO, LocalStack, ...) work without wildcard DNS.
      client = new s3.S3Client(endpoint ? { endpoint, forcePathStyle: true } : {});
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
