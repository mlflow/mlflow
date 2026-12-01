import { afterEach, beforeEach, describe, expect, it, jest } from '@jest/globals';

import {
  getBatchTracesV4,
  getExperimentTraceV3,
  getTraceV3,
  getTraceV3Data,
  getTraceV3Info,
  TracesServiceV4,
} from './api';
import { fetchAPI } from './ModelTraceExplorer.request.utils';
import { createTraceResponseParser, TraceResponseWorkerLostError } from './traceResponseParser';

jest.mock('./ModelTraceExplorer.request.utils', () => ({ fetchAPI: jest.fn(), getAjaxUrl: (url: string) => url }));
jest.mock('./traceResponseParser', () => ({
  createTraceResponseParser: jest.fn(),
  TraceResponseWorkerLostError: class extends Error {},
}));
const fetchMock = jest.mocked(fetchAPI);
const factory = jest.mocked(createTraceResponseParser);

describe('trace body response parsing', () => {
  const response = {} as Response;
  const parse =
    jest.fn<(response: Response, signal?: AbortSignal, options?: { compactPayloads?: boolean }) => Promise<unknown>>();
  const dispose = jest.fn();
  beforeEach(() => {
    factory.mockReset().mockReturnValue({ parse, dispose });
    parse.mockReset().mockResolvedValue({ spans: [] });
    dispose.mockClear();
    fetchMock
      .mockReset()
      .mockImplementation(async (_url, _method, _body, _signal, parseResponse) =>
        parseResponse ? parseResponse(response) : { native: true },
      );
  });
  afterEach(() => {
    window.dispatchEvent(new Event('pagehide'));
  });

  it('uses native JSON for bulk bodies and creates a parser only for an opted-in drawer', async () => {
    await expect(getExperimentTraceV3({ traceId: 'owned' })).resolves.toEqual({ native: true });
    await expect(getTraceV3Data('owned')).resolves.toEqual({ native: true });
    await expect(getBatchTracesV4({ traceIds: ['owned'], traceLocation: 'synthetic' })).resolves.toEqual({
      native: true,
    });
    expect(factory).not.toHaveBeenCalled();
    expect(parse).not.toHaveBeenCalled();
    expect(fetchMock.mock.calls.slice(0, 3).every((call) => call[1] === 'GET' && call[4] === undefined)).toBe(true);
    await expect(getTraceV3Info('owned')).resolves.toEqual({ native: true });
    expect(fetchMock.mock.calls[3][4]).toBeUndefined();
    await expect(getTraceV3Data('drawer', undefined, { compactPayloads: true })).resolves.toEqual({ spans: [] });
    expect(factory).toHaveBeenCalledTimes(1);
    expect(parse).toHaveBeenCalledTimes(1);
  });

  it('re-fetches a lost transferred GET body once using the original native parser', async () => {
    parse.mockRejectedValue(new TraceResponseWorkerLostError());
    await expect(getTraceV3Data('owned', undefined, { compactPayloads: true })).resolves.toEqual({ native: true });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock.mock.calls[0][0]).toBe(fetchMock.mock.calls[1][0]);
    expect(fetchMock.mock.calls[1].slice(1)).toEqual(['GET', undefined, undefined]);
    expect(parse).toHaveBeenCalledTimes(1);
  });

  it('does not retry a lost body when its caller has canceled', async () => {
    const controller = new AbortController();
    const lost = new TraceResponseWorkerLostError();
    parse.mockImplementation(async () => {
      controller.abort();
      throw lost;
    });
    await expect(getTraceV3Data('owned', controller.signal, { compactPayloads: true })).rejects.toBe(lost);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it.each([new SyntaxError('invalid JSON'), new DOMException('Aborted', 'AbortError'), new Error('network')])(
    'does not retry parsing, abort or network failures: %p',
    async (error) => {
      parse.mockRejectedValue(error);
      await expect(getTraceV3Data('owned', undefined, { compactPayloads: true })).rejects.toBe(error);
      expect(fetchMock).toHaveBeenCalledTimes(1);
    },
  );

  it('disposes the page parser and recreates it after a pagehide restoration', async () => {
    await getTraceV3Data('owned', undefined, { compactPayloads: true });
    window.dispatchEvent(new Event('pagehide'));
    expect(dispose).toHaveBeenCalledTimes(1);
    await getTraceV3Data('owned', undefined, { compactPayloads: true });
    expect(factory).toHaveBeenCalledTimes(2);
  });
});
