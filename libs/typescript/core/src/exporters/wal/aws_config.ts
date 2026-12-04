import { createHash } from 'node:crypto';
import { homedir } from 'node:os';

/** Variables whose values are secrets. The access key ID changes whenever they do. */
const SECRET_VARIABLES = new Set(['AWS_SECRET_ACCESS_KEY', 'AWS_SESSION_TOKEN']);

/**
 * A digest of the AWS configuration that the environment of this process selects: every
 * `AWS_*` variable (credential source, profile, region, endpoint, config file paths) and the
 * home directory, which holds `~/.aws`. Processes with equal digests give the AWS SDK the
 * same configuration, so they reach the same S3 endpoint with the same credentials.
 */
export function getAwsConfigFingerprint(): string {
  const variables = Object.entries(process.env)
    .map(([name, value]): [string, string | undefined] => [name.toUpperCase(), value])
    .filter(([name]) => name.startsWith('AWS_') && !SECRET_VARIABLES.has(name))
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  return createHash('sha256')
    .update(JSON.stringify([homedir(), variables]))
    .digest('hex');
}
