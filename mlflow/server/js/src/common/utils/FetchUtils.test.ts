/**
 * NOTE: this code file was automatically migrated to TypeScript using ts-migrate and
 * may contain multiple `any` type annotations and `@ts-expect-error` directives.
 * If possible, please improve types while making changes to this file. If the type
 * annotations are already looking good, please remove this comment.
 */

import { jest, describe, it, expect, beforeEach, afterEach, beforeAll, afterAll } from '@jest/globals';
import {
  defaultResponseParser,
  getDefaultHeaders,
  getDefaultHeadersFromCookies,
  getAjaxUrl,
  HTTPMethods,
  HTTPRetryStatuses,
  parseResponse,
  yamlResponseParser,
  retry,
  fetchEndpointRaw,
  fetchEndpoint,
  getJson,
  getYaml,
  putJson,
  putYaml,
  patchJson,
  patchYaml,
  postJson,
  postYaml,
  deleteJson,
  deleteYaml,
  fetchAPI,
  fetchOrFail,
} from './FetchUtils';
import { ErrorWrapper } from './ErrorWrapper';
import { setActiveWorkspace } from '../../workspaces/utils/WorkspaceUtils';

describe('FetchUtils', () => {
  beforeAll(() => {
    setActiveWorkspace('default');
  });

  afterAll(() => {
    jest.restoreAllMocks();
    setActiveWorkspace(null);
  });

  describe('getDefaultHeadersFromCookies', () => {
    it('empty cookie should result in no headers', () => {
      expect(getDefaultHeadersFromCookies('')).toEqual({});
    });
    it('cookies from static service are parsed correctly', () => {
      expect(
        getDefaultHeadersFromCookies(`a=b; mlflow-request-header-My-CSRF=1; mlflow-request-header-Hello=World; c=d`),
      ).toEqual({ 'My-CSRF': '1', Hello: 'World' });
    });
  });
  describe('getAjaxUrl', () => {
    const originalUseAbsoluteAjaxUrls = process.env['MLFLOW_USE_ABSOLUTE_AJAX_URLS'];

    afterEach(() => {
      if (originalUseAbsoluteAjaxUrls === undefined) {
        delete process.env['MLFLOW_USE_ABSOLUTE_AJAX_URLS'];
      } else {
        process.env['MLFLOW_USE_ABSOLUTE_AJAX_URLS'] = originalUseAbsoluteAjaxUrls;
      }
    });

    it('does not rewrite a fully qualified URL', () => {
      process.env['MLFLOW_USE_ABSOLUTE_AJAX_URLS'] = 'true';
      expect(getAjaxUrl('https://artifacts.example/prefix/api/2.0/mlflow-artifacts/presigned/file')).toBe(
        'https://artifacts.example/prefix/api/2.0/mlflow-artifacts/presigned/file',
      );
    });
  });
  describe('getDefaultHeaders', () => {
    afterEach(() => {
      setActiveWorkspace(null);
    });

    it('includes default workspace header when none selected', () => {
      expect(getDefaultHeaders('')).toMatchObject({ 'X-MLFLOW-WORKSPACE': 'default' });
    });

    it('includes active workspace header when selected', () => {
      setActiveWorkspace('team-a');
      expect(getDefaultHeaders('')).toMatchObject({ 'X-MLFLOW-WORKSPACE': 'team-a' });
    });
  });
  describe('fetchAPI and fetchOrFail headers', () => {
    const url = 'http://localhost/synthetic';
    const headerFormats: [string, (headers: Record<string, string>) => HeadersInit][] = [
      ['record', (headers) => headers],
      ['Headers', (headers) => new Headers(headers)],
      ['tuples', (headers) => Object.entries(headers)],
    ];
    let fetchSpy: jest.SpiedFunction<typeof fetch>;

    beforeEach(() => {
      setActiveWorkspace('team-a');
      document.cookie = 'mlflow-request-header-X-Synthetic-Default=from-cookie; path=/';
      fetchSpy = jest.spyOn(global, 'fetch').mockResolvedValue(new Response('{}', { status: 200 }));
    });

    afterEach(() => {
      document.cookie = 'mlflow-request-header-X-Synthetic-Default=; Max-Age=0; path=/';
      setActiveWorkspace(null);
      jest.restoreAllMocks();
    });

    describe.each([
      ['fetchAPI', fetchAPI],
      ['fetchOrFail', fetchOrFail],
    ] as const)('%s', (_name, fetchCall) => {
      it.each(headerFormats)('preserves %s headers alongside defaults', async (_format, makeHeaders) => {
        const headers = makeHeaders({ 'X-Synthetic-Marker': 'present' });
        await fetchCall(url, { headers });

        const sentHeaders = new Headers(fetchSpy.mock.calls[0][1]?.headers);
        expect(Object.fromEntries(sentHeaders.entries())).toEqual({
          'x-mlflow-workspace': 'team-a',
          'x-synthetic-default': 'from-cookie',
          'x-synthetic-marker': 'present',
        });
        expect(Array.from(new Headers(headers).entries())).toEqual([['x-synthetic-marker', 'present']]);
      });

      it.each(headerFormats)('lets %s headers override defaults case-insensitively', async (_format, makeHeaders) => {
        await fetchCall(url, {
          method: 'POST',
          body: 'synthetic body',
          headers: makeHeaders({
            'content-type': 'text/plain',
            'x-mlflow-workspace': '',
            'x-synthetic-default': 'caller',
          }),
        });

        const sentHeaders = new Headers(fetchSpy.mock.calls[0][1]?.headers);
        expect(sentHeaders.get('Content-Type')).toBe('text/plain');
        expect(sentHeaders.get('X-MLFLOW-WORKSPACE')).toBe('');
        expect(sentHeaders.get('X-Synthetic-Default')).toBe('caller');
      });

      it('includes defaults when headers are omitted', async () => {
        await fetchCall(url);
        const sentHeaders = new Headers(fetchSpy.mock.calls[0][1]?.headers);
        expect(sentHeaders.get('X-MLFLOW-WORKSPACE')).toBe('team-a');
        expect(sentHeaders.get('X-Synthetic-Default')).toBe('from-cookie');
        expect(sentHeaders.has('Content-Type')).toBe(false);
      });
    });

    it('fetchAPI retains JSON serialization and the default content type', async () => {
      await fetchAPI(url, { method: 'POST', body: { marker: 'present' } });
      const options = fetchSpy.mock.calls[0][1];
      expect(options?.body).toBe('{"marker":"present"}');
      expect(new Headers(options?.headers).get('Content-Type')).toBe('application/json');
    });

    it.each([undefined, {}, { headers: undefined }])(
      'fetchOrFail preserves Request headers when options are %j',
      async (options) => {
        const input = new Request(url, {
          headers: { 'X-Synthetic-Marker': 'present', 'X-MLFLOW-WORKSPACE': 'request-workspace' },
        });
        await fetchOrFail(input, options);

        const sentRequest = new Request(input, fetchSpy.mock.calls[0][1]);
        expect(fetchSpy.mock.calls[0][0]).toBe(input);
        expect(sentRequest.headers.get('X-Synthetic-Marker')).toBe('present');
        expect(sentRequest.headers.get('X-MLFLOW-WORKSPACE')).toBe('request-workspace');
        expect(sentRequest.headers.get('X-Synthetic-Default')).toBe('from-cookie');
        expect(input.headers.has('X-Synthetic-Default')).toBe(false);
      },
    );

    it.each(headerFormats)(
      'fetchOrFail uses explicit %s headers in place of Request headers',
      async (_format, makeHeaders) => {
        const input = new Request(url, { headers: { 'X-Request-Only': 'original' } });
        await fetchOrFail(input, { headers: makeHeaders({ 'X-Synthetic-Marker': 'replacement' }) });

        const sentRequest = new Request(input, fetchSpy.mock.calls[0][1]);
        expect(sentRequest.headers.get('X-Synthetic-Marker')).toBe('replacement');
        expect(sentRequest.headers.has('X-Request-Only')).toBe(false);
        expect(sentRequest.headers.get('X-MLFLOW-WORKSPACE')).toBe('team-a');
        expect(input.headers.get('X-Request-Only')).toBe('original');
      },
    );

    it('fetchOrFail accepts explicitly empty replacement headers', async () => {
      const input = new Request(url, { headers: { 'X-Synthetic-Marker': 'original' } });
      await fetchOrFail(input, { headers: {} });

      const sentRequest = new Request(input, fetchSpy.mock.calls[0][1]);
      expect(sentRequest.headers.has('X-Synthetic-Marker')).toBe(false);
      expect(sentRequest.headers.get('X-MLFLOW-WORKSPACE')).toBe('team-a');
    });
  });
  describe('parseResponse', () => {
    let mockResolve: any;
    beforeEach(() => {
      mockResolve = jest.fn();
    });
    afterEach(() => {
      jest.clearAllMocks();
    });
    it('parseResponse parser failure resolves to text', async () => {
      const invalidParser = () => {
        throw new Error('failed to parse');
      };
      const mockResponse = {
        text: () => Promise.resolve('text'),
      };
      parseResponse({ resolve: mockResolve, response: mockResponse, parser: invalidParser });
      await new Promise(setImmediate);
      expect(mockResolve).toHaveBeenCalledWith('text');
    });
    it('defaultResponseParser', async () => {
      const mockResponse = {
        text: () => Promise.resolve('{"a": 123, "b": "flying monkey"}'),
      };
      defaultResponseParser({ resolve: mockResolve, response: mockResponse });
      await new Promise(setImmediate);
      expect(mockResolve).toHaveBeenCalledWith({ a: 123, b: 'flying monkey' });
    });
    it('defaultResponseParser preserves decimal metrics as numbers', async () => {
      const mockResponse = {
        text: () => Promise.resolve('{"metric":{"value":0.00011124613492593128}}'),
      };
      defaultResponseParser({ resolve: mockResolve, response: mockResponse });
      await new Promise(setImmediate);
      expect(mockResolve).toHaveBeenCalledWith({ metric: { value: 0.00011124613492593128 } });
      expect(mockResolve.mock.calls[0][0].metric.value).toBeCloseTo(0.00011124613492593128);
    });
    it('defaultResponseParser returns objects with a standard prototype', async () => {
      const mockResponse = {
        text: () => Promise.resolve('{"metric":{"value":1}}'),
      };
      defaultResponseParser({ resolve: mockResolve, response: mockResponse });
      await new Promise(setImmediate);
      expect(Object.getPrototypeOf(mockResolve.mock.calls[0][0])).toBe(Object.prototype);
    });
    it('yamlResponseParser', async () => {
      const mockResponse = {
        text: () => Promise.resolve('artifact_path: model_signature\nflavors:\n  keras:\n    data: data\n'),
      };
      yamlResponseParser({ resolve: mockResolve, response: mockResponse });
      await new Promise(setImmediate);
      expect(mockResolve).toHaveBeenCalledWith({
        artifact_path: 'model_signature',
        flavors: { keras: { data: 'data' } },
      });
    });
  });
  describe('fetchEndpointRaw', () => {
    let mockResponse: any;
    let setTimeoutSpy: any;
    let mockFetch: any;
    let relativeUrl: any;
    let mockData: any;
    beforeEach(() => {
      // Ensure workspace is set for these tests (may be cleared by other tests)
      setActiveWorkspace('default');
      mockResponse = {
        ok: true,
        status: 200,
        statusText: 'Ok',
        text: () => Promise.resolve('{"crazy": 8}'),
      };
      mockFetch = jest.fn(() => Promise.resolve(mockResponse));
      global.fetch = mockFetch;
      setTimeoutSpy = jest.spyOn(window, 'setTimeout');
      relativeUrl = '/ajax-api/2.0/service/endpoint';
      mockData = {
        group_id: 12345,
        user_id: 'qwerty',
        experimental_user: true,
        invalid_field: undefined,
      };
    });
    afterEach(() => {
      jest.clearAllMocks();
    });
    it('default headerOptions and options are expected', () => {
      Object.values(HTTPMethods).forEach(async (method) => {
        await fetchEndpointRaw({ relativeUrl, method, data: mockData });
        expect(mockFetch).toHaveBeenCalledWith(
          relativeUrl,
          expect.objectContaining({
            dataType: 'json',
            method,
            headers: expect.objectContaining({
              'Content-Type': 'application/json; charset=utf-8',
              'X-MLFLOW-WORKSPACE': 'default',
            }),
          }),
        );
      });
    });
    it('overridden headerOptions and options are propagated correctly', () => {
      const customHeaders = { zzz_header: '123456', 'Content-Type': 'application/text' };
      const customOptions = { redirect: 'follow', dataType: 'text' };
      Object.values(HTTPMethods).forEach(async (method) => {
        await fetchEndpointRaw({
          relativeUrl,
          method,
          data: mockData,
          headerOptions: customHeaders,
          options: customOptions,
        });
        expect(mockFetch).toHaveBeenCalledWith(
          relativeUrl,
          expect.objectContaining({
            dataType: 'text',
            headers: expect.objectContaining({
              'Content-Type': 'application/text',
              zzz_header: '123456',
              'X-MLFLOW-WORKSPACE': 'default',
            }),
            method,
            redirect: 'follow',
          }),
        );
      });
    });
    it('setting timeout triggers setTimeout', async () => {
      await fetchEndpointRaw({ relativeUrl, timeoutMs: 1000 });
      // setTimeout should have been called
      expect(setTimeoutSpy).toHaveBeenCalled();
      // abort signal should've been set by abort controller
      expect(mockFetch.mock.calls[0][1].signal).not.toBeUndefined();
    });
    it('without setting timeout setTimeout is not triggered', async () => {
      await fetchEndpointRaw({ relativeUrl });
      // setTimeout should NOT have been called
      expect(setTimeoutSpy).not.toHaveBeenCalled();
      // signal should be undefined
      expect(mockFetch.mock.calls[0][1].signal).toBeUndefined();
    });
  });
  describe('retry', () => {
    let mockFn: any;
    let mockSuccess: any;
    let mockError: any;
    let mockSuccessCondition: any;
    let mockErrorCondition: any;
    let setTimeoutSpy: any;
    const retryWithMocks = ({ retries = 5, interval = 5, retryIntervalMultiplier = 1 }) =>
      retry(mockFn, {
        retries: retries,
        interval: interval,
        retryIntervalMultiplier: retryIntervalMultiplier,
        successCondition: mockSuccessCondition,
        success: mockSuccess,
        errorCondition: mockErrorCondition,
        error: mockError,
      });
    beforeEach(() => {
      mockFn = jest.fn(() => 'response string');
      mockSuccess = jest.fn();
      mockError = jest.fn();
      mockSuccessCondition = jest.fn(() => true);
      mockErrorCondition = jest.fn(() => false);
      setTimeoutSpy = jest.spyOn(window, 'setTimeout');
    });
    afterEach(() => {
      jest.clearAllMocks();
    });
    it('retry triggers success callback on successCondition=true', async () => {
      mockSuccessCondition = jest.fn(() => true);
      mockErrorCondition = jest.fn(() => false);
      await retryWithMocks({});
      // trigger fn and no timeout
      expect(mockFn).toHaveBeenCalledTimes(1);
      expect(setTimeoutSpy).not.toHaveBeenCalled();
      // success callback is triggered with response
      expect(mockSuccess).toHaveBeenCalledTimes(1);
      expect(mockSuccess).toHaveBeenCalledWith({ res: 'response string' });
      // error callback is not triggered
      expect(mockError).not.toHaveBeenCalled();
    });
    it('retry triggers error callback on errorCondition=true', async () => {
      mockSuccessCondition = jest.fn(() => false);
      mockErrorCondition = jest.fn(() => true);
      await retryWithMocks({});
      // trigger fn and no timeout
      expect(mockFn).toHaveBeenCalledTimes(1);
      expect(setTimeoutSpy).not.toHaveBeenCalled();
      // error callback is triggered with response
      expect(mockError).toHaveBeenCalledTimes(1);
      expect(mockError).toHaveBeenCalledWith({ res: 'response string' });
      // success callback is not triggered
      expect(mockSuccess).not.toHaveBeenCalled();
    });
    it('retry triggers success callback when both successCondition and errorCondition are true', async () => {
      mockSuccessCondition = jest.fn(() => true);
      mockErrorCondition = jest.fn(() => true);
      await retryWithMocks({});
      // trigger fn and no timeout
      expect(mockFn).toHaveBeenCalledTimes(1);
      expect(setTimeoutSpy).not.toHaveBeenCalled();
      // success callback is triggered with response
      expect(mockSuccess).toHaveBeenCalledTimes(1);
      expect(mockSuccess).toHaveBeenCalledWith({ res: 'response string' });
      // error callback is not triggered
      expect(mockError).not.toHaveBeenCalled();
    });
    it('retry triggers error callback on exception', async () => {
      mockFn = jest.fn(() => {
        throw new Error('oops');
      });
      await retryWithMocks({});
      expect(mockFn).toHaveBeenCalledTimes(1);
      expect(setTimeoutSpy).not.toHaveBeenCalled();
      // error callback is triggered with the err
      expect(mockError).toHaveBeenCalledTimes(1);
      expect(mockError).toHaveBeenCalledWith({ err: new Error('oops') });
      // success callback is not triggered
      expect(mockSuccess).not.toHaveBeenCalled();
    });
    it('retry triggers success callback after satisfying successCondition within retry limits', async () => {
      let n = 0;
      // make the function success after 3 retries
      mockSuccessCondition = jest.fn(() => {
        const res = n === 3;
        n += 1;
        return res;
      });
      mockErrorCondition = jest.fn(() => false);
      await retryWithMocks({});
      // function is triggered for 4 times and we've set timeout for 3 times
      expect(mockFn).toHaveBeenCalledTimes(4);
      expect(setTimeoutSpy).toHaveBeenCalledTimes(3);
      // success callback is triggered after 3 retries with the response
      expect(mockSuccess).toHaveBeenCalledTimes(1);
      expect(mockSuccess).toHaveBeenCalledWith({ res: 'response string' });
      // error callback is not triggered
      expect(mockError).not.toHaveBeenCalled();
    });
    it('retry triggers error callback after reaching retry limits', async () => {
      mockSuccessCondition = jest.fn(() => false);
      mockErrorCondition = jest.fn(() => false);
      await retryWithMocks({});
      // function is triggered for 6 times and we've set timeout for 5 times
      expect(mockFn).toHaveBeenCalledTimes(6);
      expect(setTimeoutSpy).toHaveBeenCalledTimes(5);
      // error callback is triggered after 5 retries with the response
      expect(mockError).toHaveBeenCalledTimes(1);
      expect(mockError).toHaveBeenCalledWith({ res: 'response string' });
      // success callback is not triggered
      expect(mockSuccess).not.toHaveBeenCalled();
    });
    it('retryIntervalMultiplier changes retry interval', async () => {
      mockSuccessCondition = jest.fn(() => false);
      mockErrorCondition = jest.fn(() => false);
      await retryWithMocks({ retries: 5, interval: 100, retryIntervalMultiplier: 2 });
      expect(mockFn).toHaveBeenCalledTimes(6);
      let i = 0;
      [100, 200, 400, 800, 1600].forEach((interval) => {
        expect(setTimeoutSpy.mock.calls[i][1]).toEqual(interval);
        i += 1;
      });
    });
  });
  describe('fetchEndpoint', () => {
    it('fetchEndpoint resolves on ok response', async () => {
      const okResponse = { ok: true, status: 200, text: () => Promise.resolve('{"dope": "ape"}') };
      // @ts-expect-error TS(2322): Type 'Mock<Promise<{ ok: boolean; status: number; ... Remove this comment to see the full error message
      jest.spyOn(global, 'fetch').mockImplementation(() => Promise.resolve(okResponse));
      await expect(fetchEndpoint({ relativeUrl: 'http://localhost:3000' })).resolves.toEqual({
        dope: 'ape',
      });
    });
    it.each(HTTPRetryStatuses)(
      'fetchEndpoint resolves on consecutive retry status and a final valid response',
      async (retryStatus) => {
        const tooManyRequestsResponse = {
          ok: false,
          status: retryStatus,
          statusText: 'TooManyRequests',
        };
        const okResponse = {
          ok: true,
          status: 200,
          text: () => Promise.resolve('{"sorry": "I am late"}'),
        };
        const responses = [...Array(2).fill(tooManyRequestsResponse), okResponse];
        // pop the head of the array on each call
        jest.spyOn(global, 'fetch').mockImplementation(() => Promise.resolve(responses.shift()));
        await expect(
          fetchEndpoint({
            relativeUrl: 'http://localhost:3000',
            initialDelay: 5,
            retries: 4,
          }),
        ).resolves.toEqual({ sorry: 'I am late' });
      },
    );
    it.each(HTTPRetryStatuses)(
      'fetchEndpoint rejects on consecutive retry status and no valid response',
      async (retryStatus) => {
        const tooManyRequestsResponse = {
          ok: false,
          status: retryStatus,
          text: () => Promise.resolve('{error_code: "TooManyRequests", message: "TooManyRequests"}'),
        };
        const responses = Array(3).fill(tooManyRequestsResponse);
        jest.spyOn(global, 'fetch').mockImplementation(() => Promise.resolve(responses.shift()));
        await expect(
          fetchEndpoint({
            relativeUrl: 'http://localhost:3000',
            initialDelay: 5,
            retries: 2,
          }),
        ).rejects.toEqual(new ErrorWrapper('{error_code: "TooManyRequests", message: "TooManyRequests"}', retryStatus));
      },
    );
    it('fetchEndpoint rejects on non retry status failures', async () => {
      const permissionDeniedResponse = {
        ok: false,
        status: 403,
        text: () => Promise.resolve('{error_code: "PermissionDenied", message: "PermissionDenied"}'),
      };
      // @ts-expect-error TS(2322): Type 'Mock<Promise<{ ok: boolean; status: number; ... Remove this comment to see the full error message
      jest.spyOn(global, 'fetch').mockImplementation(() => Promise.resolve(permissionDeniedResponse));
      await expect(
        fetchEndpoint({
          relativeUrl: 'http://localhost:3000',
          initialDelay: 5,
          retries: 2,
        }),
      ).rejects.toEqual(new ErrorWrapper('{error_code: "PermissionDenied", message: "PermissionDenied"}', 403));
    });
    it('fetchEndpoint rejects on random exceptions', async () => {
      const randomError = new Error('something went wrong...');
      jest.spyOn(global, 'fetch').mockImplementation(() => Promise.reject(randomError));
      await expect(
        fetchEndpoint({
          relativeUrl: 'http://localhost:3000',
          initialDelay: 5,
          retries: 2,
        }),
      ).rejects.toEqual(new ErrorWrapper(new Error('something went wrong...'), 500));
    });
  });
  describe('fetchEndpoint syntactic sugars', () => {
    let mockResponse: any;
    let mockFetch: any;
    let relativeUrl: any;
    let mockData: any;
    beforeEach(() => {
      // Ensure workspace is set for these tests (may be cleared by other tests)
      setActiveWorkspace('default');
      mockResponse = {
        ok: true,
        status: 200,
        statusText: 'Ok',
        text: () => Promise.resolve('{"crazy": 8}'),
      };
      mockFetch = jest.fn(() => Promise.resolve(mockResponse));
      global.fetch = mockFetch;
      relativeUrl = '/ajax-api/2.0/service/endpoint';
      mockData = {
        group_id: 12345,
        user_id: 'qwerty',
        experimental_user: false,
        null_field: null,
        undefined_field: undefined,
      };
    });
    afterEach(() => {
      jest.clearAllMocks();
    });
    it('GET requests bake data in query params', () => {
      [getJson, getYaml].forEach(async (getCall) => {
        await getCall({ relativeUrl, data: mockData });
        expect(mockFetch).toHaveBeenCalledWith(
          `${relativeUrl}?group_id=12345&user_id=qwerty&experimental_user=false&null_field=null`,
          expect.objectContaining({
            dataType: 'json',
            method: 'GET',
            headers: expect.objectContaining({
              'Content-Type': 'application/json; charset=utf-8',
              'X-MLFLOW-WORKSPACE': 'default',
            }),
          }),
        );
      });
    });
    it('other requests pass data to request body', () => {
      [
        { fetchCall: putJson, method: HTTPMethods.PUT },
        { fetchCall: putYaml, method: HTTPMethods.PUT },
        { fetchCall: patchJson, method: HTTPMethods.PATCH },
        { fetchCall: patchYaml, method: HTTPMethods.PATCH },
        { fetchCall: postJson, method: HTTPMethods.POST },
        { fetchCall: postYaml, method: HTTPMethods.POST },
        { fetchCall: deleteJson, method: HTTPMethods.DELETE },
        { fetchCall: deleteYaml, method: HTTPMethods.DELETE },
      ].forEach((args) => {
        const { fetchCall, method } = args;
        const mockArrayData = [1, undefined, null, 2];
        const mockStringData = '[1, undefined, null, 2]';
        fetchCall({ relativeUrl, data: mockData });
        expect(mockFetch).toHaveBeenLastCalledWith(
          relativeUrl,
          expect.objectContaining({
            dataType: 'json',
            body: JSON.stringify({
              group_id: 12345,
              user_id: 'qwerty',
              experimental_user: false,
              null_field: null,
            }),
            headers: expect.objectContaining({
              'Content-Type': 'application/json; charset=utf-8',
              'X-MLFLOW-WORKSPACE': 'default',
            }),
            method,
          }),
        );
        fetchCall({ relativeUrl, data: mockArrayData });
        expect(mockFetch).toHaveBeenLastCalledWith(
          relativeUrl,
          expect.objectContaining({
            dataType: 'json',
            body: JSON.stringify([1, null, 2]),
            headers: expect.objectContaining({
              'Content-Type': 'application/json; charset=utf-8',
              'X-MLFLOW-WORKSPACE': 'default',
            }),
            method,
          }),
        );
        fetchCall({ relativeUrl, data: mockStringData });
        expect(mockFetch).toHaveBeenCalledWith(
          relativeUrl,
          expect.objectContaining({
            dataType: 'json',
            body: mockStringData,
            headers: expect.objectContaining({
              'Content-Type': 'application/json; charset=utf-8',
              'X-MLFLOW-WORKSPACE': 'default',
            }),
            method,
          }),
        );
      });
    });
  });
});
