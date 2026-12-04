import os from 'node:os';
import { getAwsConfigFingerprint } from '../../../src/exporters/wal/aws_config';

describe('getAwsConfigFingerprint', () => {
  const savedEnv = { ...process.env };

  afterEach(() => {
    process.env = { ...savedEnv };
    jest.restoreAllMocks();
  });

  it.each([
    ['AWS_PROFILE', 'other-profile'],
    ['AWS_ACCESS_KEY_ID', 'other-key'],
    ['AWS_REGION', 'eu-west-1'],
    ['AWS_ENDPOINT_URL_S3', 'http://localhost:9000'],
    ['AWS_CONFIG_FILE', '/other/config'],
  ])('changes with %s', (name, value) => {
    delete process.env[name];
    const withoutVariable = getAwsConfigFingerprint();

    process.env[name] = value;

    expect(getAwsConfigFingerprint()).not.toBe(withoutVariable);
  });

  it('changes with the home directory, which holds ~/.aws', () => {
    const fingerprint = getAwsConfigFingerprint();

    jest.spyOn(os, 'homedir').mockReturnValue('/home/another-user');

    expect(getAwsConfigFingerprint()).not.toBe(fingerprint);
  });

  it.each(['AWS_SECRET_ACCESS_KEY', 'AWS_SESSION_TOKEN', 'MLFLOW_TRACKING_TOKEN'])(
    'does not depend on %s',
    (name) => {
      delete process.env[name];
      const withoutVariable = getAwsConfigFingerprint();

      process.env[name] = 'value';

      expect(getAwsConfigFingerprint()).toBe(withoutVariable);
    },
  );

  it('does not depend on the order of the variables', () => {
    delete process.env.AWS_PROFILE;
    delete process.env.AWS_REGION;
    process.env.AWS_PROFILE = 'dev';
    process.env.AWS_REGION = 'us-west-2';
    const fingerprint = getAwsConfigFingerprint();

    delete process.env.AWS_PROFILE;
    process.env.AWS_PROFILE = 'dev';

    expect(getAwsConfigFingerprint()).toBe(fingerprint);
  });
});
