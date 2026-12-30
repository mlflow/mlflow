import { describe, it, expect } from '@jest/globals';
import { containsNonAsciiCharacters, hasNonAsciiApiKey, isApiKeySecretField, isNewSecretComplete } from './secretUtils';

describe('containsNonAsciiCharacters', () => {
  it.each([
    ['sk-abc123', false],
    ['', false],
    ['key with spaces and !@#$%^&*()', false],
    ['가나다', true],
    ['나-abc123', true],
    ['sk-ａｂｃ', true],
    ['sk-abcé', true],
    ['sk-abc😀', true],
  ])('returns the expected result for %j', (value, expected) => {
    expect(containsNonAsciiCharacters(value)).toBe(expected);
  });
});

describe('isApiKeySecretField', () => {
  it('excludes JSON credential fields', () => {
    expect(isApiKeySecretField('api_key')).toBe(true);
    expect(isApiKeySecretField('aws_secret_access_key')).toBe(true);
    expect(isApiKeySecretField('vertex_credentials')).toBe(false);
    expect(isApiKeySecretField('portkey_config')).toBe(false);
  });
});

describe('hasNonAsciiApiKey', () => {
  it('detects non-ASCII characters in API key fields', () => {
    expect(hasNonAsciiApiKey({ api_key: '가나다' })).toBe(true);
    expect(hasNonAsciiApiKey({ aws_access_key_id: 'AKIA', aws_secret_access_key: '나-secret' })).toBe(true);
  });

  it('accepts ASCII API keys and empty input', () => {
    expect(hasNonAsciiApiKey({ api_key: 'sk-abc123' })).toBe(false);
    expect(hasNonAsciiApiKey({})).toBe(false);
    expect(hasNonAsciiApiKey(undefined)).toBe(false);
  });

  it('ignores JSON credential fields', () => {
    expect(hasNonAsciiApiKey({ vertex_credentials: '{"client_email": "서비스@example.com"}' })).toBe(false);
    expect(hasNonAsciiApiKey({ api_key: 'pk-abc123', portkey_config: '{"metadata": {"팀": "검색"}}' })).toBe(false);
  });
});

describe('isNewSecretComplete', () => {
  const mode = {
    mode: 'test-mode',
    display_name: 'Test authentication',
    secret_fields: [
      { name: 'api_key', type: 'string', required: true },
      { name: 'second_key', type: 'string', required: true },
      { name: 'optional_key', type: 'string', required: false },
    ],
    config_fields: [{ name: 'project', type: 'string', required: true }],
  };
  const config = { default_mode: mode.mode, auth_modes: [mode] };
  const secret = {
    name: 'test-connection',
    authMode: mode.mode,
    secretFields: { api_key: 'synthetic-key', second_key: 'second-synthetic-key' },
    configFields: { project: 'test-project' },
  };

  it('requires a loaded, recognized auth mode', () => {
    expect(isNewSecretComplete(secret, undefined)).toBe(false);
    expect(isNewSecretComplete({ ...secret, authMode: 'unknown' }, config)).toBe(false);
    expect(isNewSecretComplete(undefined, config)).toBe(false);
  });

  it('accepts optional fields being absent but requires every required secret', () => {
    expect(isNewSecretComplete(secret, config)).toBe(true);
    expect(isNewSecretComplete({ ...secret, secretFields: { api_key: 'synthetic' } }, config)).toBe(false);
    expect(isNewSecretComplete({ ...secret, secretFields: { ...secret.secretFields, second_key: '  ' } }, config)).toBe(
      false,
    );
    expect(isNewSecretComplete({ ...secret, secretFields: { unrelated: 'synthetic' } }, config)).toBe(false);
  });

  it('requires nonblank names and configuration values', () => {
    expect(isNewSecretComplete({ ...secret, name: '  ' }, config)).toBe(false);
    expect(isNewSecretComplete({ ...secret, configFields: {} }, config)).toBe(false);
    expect(isNewSecretComplete({ ...secret, configFields: { project: '  ' } }, config)).toBe(false);
  });

  it('allows modes with optional secrets only and no required configuration', () => {
    expect(
      isNewSecretComplete(
        { ...secret, secretFields: {}, configFields: {} },
        {
          ...config,
          auth_modes: [
            { ...mode, secret_fields: [{ name: 'api_key', type: 'string', required: false }], config_fields: [] },
          ],
        },
      ),
    ).toBe(true);
  });

  it('allows credential-free modes while enforcing their required configuration', () => {
    const credentialFreeConfig = { ...config, auth_modes: [{ ...mode, secret_fields: [] }] };
    expect(isNewSecretComplete({ ...secret, secretFields: {} }, credentialFreeConfig)).toBe(true);
    expect(isNewSecretComplete({ ...secret, secretFields: {}, configFields: {} }, credentialFreeConfig)).toBe(false);
  });

  it('keeps the API-key ASCII guard and JSON credential exemption', () => {
    expect(
      isNewSecretComplete({ ...secret, secretFields: { ...secret.secretFields, api_key: '가나다' } }, config),
    ).toBe(false);
    expect(
      isNewSecretComplete(
        { ...secret, secretFields: { vertex_credentials: '{"client_email":"서비스@example.com"}' } },
        {
          ...config,
          auth_modes: [{ ...mode, secret_fields: [{ name: 'vertex_credentials', type: 'string', required: true }] }],
        },
      ),
    ).toBe(true);
  });
});
