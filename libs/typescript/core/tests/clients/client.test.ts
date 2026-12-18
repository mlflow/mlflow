import { randomUUID } from 'crypto';
import * as mlflow from '../../src';
import { MlflowClient, type SearchTracesOptions } from '../../src/clients/client';
import type { ArtifactsClient } from '../../src/clients/artifacts';
import { S3ArtifactStore } from '../../src/clients/artifacts/s3';
import { SpansLocation, TraceTagKey } from '../../src/core/constants';
import { Feedback } from '../../src/core/entities/assessment';
import { Span } from '../../src/core/entities/span';
import { Trace } from '../../src/core/entities/trace';
import { TraceData } from '../../src/core/entities/trace_data';
import { TraceInfo } from '../../src/core/entities/trace_info';
import { TraceLocationType } from '../../src/core/entities/trace_location';
import { TraceState } from '../../src/core/entities/trace_state';
import {
  convertHrTimeToNanoSeconds,
  encodeSpanIdToBase64,
  encodeTraceIdToBase64,
} from '../../src/core/utils';
import { JSONBig } from '../../src/core/utils/json';
import { createAuthProvider, type AuthProvider } from '../../src/auth';
import { TEST_TRACKING_URI } from '../helper';

/**
 * Answer the requests whose URL contains one of the keys of `responses`, and send the others
 * to the tracking server.
 */
function interceptFetch(responses: Record<string, () => Response>) {
  const realFetch = global.fetch;
  return jest.spyOn(global, 'fetch').mockImplementation((input, init) => {
    const url = input instanceof Request ? input.url : String(input);
    const match = Object.keys(responses).find((urlPart) => url.includes(urlPart));
    return match ? Promise.resolve(responses[match]()) : realFetch(input, init);
  });
}

function requestedUrls(fetchSpy: jest.SpyInstance): string[] {
  return fetchSpy.mock.calls.map(([input]) => String(input));
}

/**
 * The answer of a server without the get endpoint, which routes the request to GetTraceInfo
 * with trace ID "get".
 */
function getTraceNotSupported(): Response {
  return new Response(
    JSON.stringify({
      error_code: 'RESOURCE_DOES_NOT_EXIST',
      message: "Trace with ID 'get' not found.",
    }),
    { status: 404 },
  );
}

describe('MlflowClient', () => {
  let client: MlflowClient;
  let experimentId: string;

  beforeEach(async () => {
    const authProvider = createAuthProvider({ trackingUri: TEST_TRACKING_URI });
    client = new MlflowClient({ trackingUri: TEST_TRACKING_URI, authProvider });

    // Create a new experiment for each test
    const experimentName = `test-experiment-${Date.now()}-${Math.random().toString(36).substring(2, 15)}`;
    experimentId = await client.createExperiment(experimentName);
  });

  afterEach(async () => {
    // Clean up: delete the experiment
    try {
      await client.deleteExperiment(experimentId);
    } catch (error) {
      console.warn('Failed to delete experiment:', error);
    }
  });

  /**
   * Export a trace whose `traces.json` upload fails, so that the spans the tracking server
   * ingests through OTLP are the only copy.
   */
  const exportTraceWithoutArtifact = async (): Promise<string> => {
    const fetchSpy = interceptFetch({
      '/mlflow-artifacts/': () => new Response('artifact store is down', { status: 500 }),
    });
    const errorSpy = jest.spyOn(console, 'error').mockImplementation();
    try {
      mlflow.init({ trackingUri: TEST_TRACKING_URI, experimentId });
      const span = mlflow.startSpan({ name: 'tracking-store-span' });
      span.setInputs({ question: 'What is MLflow?' });
      span.setOutputs({ answer: 'An ML platform' });
      span.end();
      await mlflow.flushTraces();
      return span.traceId;
    } finally {
      fetchSpy.mockRestore();
      errorSpy.mockRestore();
    }
  };

  /**
   * Export a trace as the SDK does on this server: its span is in the tracking store and in
   * `traces.json`.
   */
  const exportTrace = async (): Promise<string> => {
    mlflow.init({ trackingUri: TEST_TRACKING_URI, experimentId });
    const span = mlflow.startSpan({ name: 'exported-span' });
    span.setInputs({ question: 'What is MLflow?' });
    span.end();
    await mlflow.flushTraces();
    return span.traceId;
  };

  /**
   * Create a trace whose spans are stored in `traces.json` only, so that it has no spans
   * location tag.
   */
  const createArtifactOnlyTrace = async (requestTime: number = 1000): Promise<string> => {
    const hexTraceId = randomUUID().replace(/-/g, '');
    const traceId = `tr-${hexTraceId}`;
    const traceInfo = await client.createTrace(
      new TraceInfo({
        traceId,
        traceLocation: {
          type: TraceLocationType.MLFLOW_EXPERIMENT,
          mlflowExperiment: { experimentId },
        },
        state: TraceState.OK,
        requestTime,
      }),
    );
    const span = Span.fromJson({
      trace_id: encodeTraceIdToBase64(hexTraceId),
      span_id: encodeSpanIdToBase64('0123456789abcdef'),
      parent_span_id: '',
      name: 'artifact-span',
      start_time_unix_nano: 1_000_000_000n,
      end_time_unix_nano: 2_000_000_000n,
      status: { code: 'STATUS_CODE_OK', message: '' },
      attributes: {
        'mlflow.traceRequestId': traceId,
        'mlflow.spanInputs': { question: 'Is this from the artifact?' },
      },
      events: [],
    });
    await client.uploadTraceData(traceInfo, new TraceData([span]));
    return traceId;
  };

  /**
   * Give a trace whose span is in the tracking store a `traces.json` as well, which is what
   * the exporter leaves when the tracking server does not accept the spans of an export. The
   * artifact holds a span that the tracking store lacks, and a copy of the span that the
   * tracking store has.
   */
  const uploadArtifactSpans = async (traceId: string): Promise<void> => {
    const [storedSpan] = (await client.getTrace(traceId)).data.spans;
    const startTime = convertHrTimeToNanoSeconds(storedSpan.startTime);
    const artifactSpan = (name: string, spanId: string, parentId: string | null) =>
      Span.fromJson({
        trace_id: encodeTraceIdToBase64(traceId.replace(/^tr-/, '')),
        span_id: encodeSpanIdToBase64(spanId),
        parent_span_id: parentId == null ? '' : encodeSpanIdToBase64(parentId),
        name,
        start_time_unix_nano: startTime + 1n,
        end_time_unix_nano: startTime + 2n,
        status: { code: 'STATUS_CODE_OK', message: '' },
        attributes: { 'mlflow.traceRequestId': traceId },
        events: [],
      });
    await client.uploadTraceData(
      await client.getTraceInfo(traceId),
      new TraceData([
        artifactSpan('artifact-only-span', '0123456789abcdef', storedSpan.spanId),
        artifactSpan('copy-of-tracking-store-span', storedSpan.spanId, null),
      ]),
    );
  };

  /**
   * Record in the trace metadata how many spans the trace has, as the Python exporter does
   * when a trace ends. The tracking server reports a trace as not fully exported, and leaves
   * it out of batchGet, while its tracking store has fewer spans than that.
   */
  const announceSpanCount = async (traceId: string, spanCount: number): Promise<void> => {
    const traceInfo = await client.getTraceInfo(traceId);
    await client.createTrace(
      new TraceInfo({
        traceId,
        traceLocation: traceInfo.traceLocation,
        state: traceInfo.state,
        requestTime: traceInfo.requestTime,
        traceMetadata: { 'mlflow.trace.sizeStats': JSON.stringify({ num_spans: spanCount }) },
      }),
    );
  };

  describe('createTrace', () => {
    it('should create a trace', async () => {
      const traceId = randomUUID();
      const traceInfo = new TraceInfo({
        traceId: traceId,
        traceLocation: {
          type: TraceLocationType.MLFLOW_EXPERIMENT,
          mlflowExperiment: {
            experimentId: experimentId,
          },
        },
        state: TraceState.OK,
        requestTime: 1000,
        executionDuration: 500,
        requestPreview: '{"input":"test"}',
        responsePreview: '{"output":"result"}',
        clientRequestId: 'client-request-id',
        traceMetadata: { 'meta-key': 'meta-value' },
        tags: { 'tag-key': 'tag-value' },
        assessments: [],
      });

      const createdTraceInfo = await client.createTrace(traceInfo);

      expect(createdTraceInfo).toBeInstanceOf(TraceInfo);
      expect(createdTraceInfo.traceId).toBe(traceId);
      expect(createdTraceInfo.state).toBe(TraceState.OK);
      expect(createdTraceInfo.requestTime).toBe(1000);
      expect(createdTraceInfo.executionDuration).toBe(500);
      expect(createdTraceInfo.traceLocation.type).toBe(TraceLocationType.MLFLOW_EXPERIMENT);
      expect(createdTraceInfo.traceLocation.mlflowExperiment?.experimentId).toBe(experimentId);
      expect(createdTraceInfo.requestPreview).toBe('{"input":"test"}');
      expect(createdTraceInfo.responsePreview).toBe('{"output":"result"}');
      expect(createdTraceInfo.clientRequestId).toBe('client-request-id');
      expect(createdTraceInfo.traceMetadata).toMatchObject({ 'meta-key': 'meta-value' });
      expect(createdTraceInfo.tags).toEqual({
        'tag-key': 'tag-value',
        'mlflow.artifactLocation': expect.any(String),
      });
      expect(createdTraceInfo.assessments).toEqual([]);
    });

    it('should create a trace with error state', async () => {
      const traceId = randomUUID();
      const traceInfo = new TraceInfo({
        traceId: traceId,
        traceLocation: {
          type: TraceLocationType.MLFLOW_EXPERIMENT,
          mlflowExperiment: {
            experimentId: experimentId,
          },
        },
        state: TraceState.ERROR,
        requestTime: 1000,
      });

      const createdTraceInfo = await client.createTrace(traceInfo);

      expect(createdTraceInfo).toBeInstanceOf(TraceInfo);
      expect(createdTraceInfo.traceId).toBe(traceId);
      expect(createdTraceInfo.state).toBe(TraceState.ERROR);
      expect(createdTraceInfo.requestTime).toBe(1000);
      expect(createdTraceInfo.traceLocation.type).toBe(TraceLocationType.MLFLOW_EXPERIMENT);
      expect(createdTraceInfo.traceLocation.mlflowExperiment?.experimentId).toBe(experimentId);
    });
  });

  describe('getTraceInfo', () => {
    it('should retrieve trace info for an existing trace', async () => {
      const traceId = randomUUID();
      const traceInfo = new TraceInfo({
        traceId: traceId,
        traceLocation: {
          type: TraceLocationType.MLFLOW_EXPERIMENT,
          mlflowExperiment: {
            experimentId: experimentId,
          },
        },
        state: TraceState.OK,
        requestTime: 1000,
      });
      await client.createTrace(traceInfo);

      // Now retrieve it
      const retrievedTraceInfo = await client.getTraceInfo(traceId);

      expect(retrievedTraceInfo).toBeInstanceOf(TraceInfo);
      expect(retrievedTraceInfo.traceId).toBe(traceId);
      expect(retrievedTraceInfo.state).toBe(TraceState.OK);
      expect(retrievedTraceInfo.requestTime).toBe(1000);
    });
  });

  describe('getTrace', () => {
    it('should read the spans of a tracking-store trace from the tracking server', async () => {
      const traceId = await exportTraceWithoutArtifact();
      const fetchSpy = jest.spyOn(global, 'fetch');

      try {
        const trace = await client.getTrace(traceId);

        expect(trace.info.traceId).toBe(traceId);
        expect(trace.info.tags[TraceTagKey.SPANS_LOCATION]).toBe(SpansLocation.TRACKING_STORE);
        expect(trace.data.spans).toHaveLength(1);
        const [span] = trace.data.spans;
        expect(span.name).toBe('tracking-store-span');
        expect(span.traceId).toBe(traceId);
        expect(span.inputs).toEqual({ question: 'What is MLflow?' });
        expect(span.outputs).toEqual({ answer: 'An ML platform' });
        // The trace has no `traces.json`, and the failed download of it is not an error.
        expect(requestedUrls(fetchSpy).sort()).toEqual([
          `${TEST_TRACKING_URI}/api/2.0/mlflow-artifacts/artifacts/${experimentId}/traces/${traceId}/artifacts/traces.json`,
          `${TEST_TRACKING_URI}/api/3.0/mlflow/traces/get?trace_id=${traceId}`,
          `${TEST_TRACKING_URI}/api/3.0/mlflow/traces/${traceId}`,
        ]);
      } finally {
        fetchSpy.mockRestore();
      }
    });

    it('should add the spans that a tracking-store trace has in the artifact', async () => {
      const traceId = await exportTraceWithoutArtifact();
      await uploadArtifactSpans(traceId);

      const trace = await client.getTrace(traceId);

      expect(trace.info.tags[TraceTagKey.SPANS_LOCATION]).toBe(SpansLocation.TRACKING_STORE);
      expect(trace.data.spans.map((span) => span.name)).toEqual([
        'tracking-store-span',
        'artifact-only-span',
      ]);
      const [storedSpan, artifactSpan] = trace.data.spans;
      expect(storedSpan.inputs).toEqual({ question: 'What is MLflow?' });
      expect(artifactSpan.parentId).toBe(storedSpan.spanId);
    });

    it('should read a trace that the tracking server reports as incomplete from the artifact', async () => {
      // The tracking store has one of the two spans that the trace metadata announces, and
      // the artifact has both.
      const traceId = await exportTraceWithoutArtifact();
      await uploadArtifactSpans(traceId);
      await announceSpanCount(traceId, 2);
      const fetchSpy = jest.spyOn(global, 'fetch');

      try {
        const trace = await client.getTrace(traceId);

        expect(trace.info.traceId).toBe(traceId);
        expect(trace.data.spans.map((span) => span.name)).toEqual([
          'artifact-only-span',
          'copy-of-tracking-store-span',
        ]);
        const getTraceRequest = requestedUrls(fetchSpy).findIndex((url) =>
          url.includes('/mlflow/traces/get?'),
        );
        const getTraceResponse = (await fetchSpy.mock.results[getTraceRequest].value) as Response;
        expect(getTraceResponse.status).toBe(404);
      } finally {
        fetchSpy.mockRestore();
      }
    });

    it('should read a trace from the artifact when the request to the tracking server fails temporarily', async () => {
      const traceId = await exportTrace();
      const fetchSpy = interceptFetch({
        '/mlflow/traces/get?': () => new Response('Service unavailable', { status: 503 }),
      });
      const warnSpy = jest.spyOn(console, 'warn').mockImplementation();

      try {
        const trace = await client.getTrace(traceId);

        expect(trace.info.traceId).toBe(traceId);
        expect(trace.info.tags[TraceTagKey.SPANS_LOCATION]).toBe(SpansLocation.TRACKING_STORE);
        expect(trace.data.spans.map((span) => span.name)).toEqual(['exported-span']);
        expect(trace.data.spans[0].inputs).toEqual({ question: 'What is MLflow?' });
        expect(warnSpy.mock.calls).toEqual([
          [
            `Failed to get the spans of trace ${traceId} from the tracking server, so they were read from the trace artifact:`,
            expect.objectContaining({ status: 503 }),
          ],
        ]);
      } finally {
        fetchSpy.mockRestore();
        warnSpy.mockRestore();
      }
    });

    it('should read the spans of a trace without the spans location tag from the artifact', async () => {
      const traceId = await createArtifactOnlyTrace();
      const fetchSpy = jest.spyOn(global, 'fetch');

      try {
        const trace = await client.getTrace(traceId);

        expect(trace.info.tags).not.toHaveProperty([TraceTagKey.SPANS_LOCATION]);
        expect(trace.data.spans).toHaveLength(1);
        expect(trace.data.spans[0].name).toBe('artifact-span');
        expect(trace.data.spans[0].inputs).toEqual({ question: 'Is this from the artifact?' });
        expect(requestedUrls(fetchSpy)).toEqual([
          `${TEST_TRACKING_URI}/api/3.0/mlflow/traces/${traceId}`,
          expect.stringMatching(/\/mlflow-artifacts\/.*\/traces\.json$/),
        ]);
      } finally {
        fetchSpy.mockRestore();
      }
    });

    it('should fall back to batchGet when the server does not have the get endpoint', async () => {
      const traceId = await exportTraceWithoutArtifact();
      const fetchSpy = interceptFetch({ '/mlflow/traces/get?': getTraceNotSupported });

      try {
        const trace = await client.getTrace(traceId);

        expect(trace.info.traceId).toBe(traceId);
        expect(trace.data.spans).toHaveLength(1);
        expect(trace.data.spans[0].name).toBe('tracking-store-span');
        expect(trace.data.spans[0].inputs).toEqual({ question: 'What is MLflow?' });
        const traceRequests = requestedUrls(fetchSpy).filter((url) =>
          url.includes('/mlflow/traces/'),
        );
        expect(traceRequests).toEqual([
          `${TEST_TRACKING_URI}/api/3.0/mlflow/traces/${traceId}`,
          `${TEST_TRACKING_URI}/api/3.0/mlflow/traces/get?trace_id=${traceId}`,
          `${TEST_TRACKING_URI}/api/3.0/mlflow/traces/batchGet?trace_ids=${traceId}`,
        ]);
      } finally {
        fetchSpy.mockRestore();
      }
    });

    it('should fail when the batchGet fallback does not return the trace', async () => {
      const traceId = await exportTraceWithoutArtifact();
      const fetchSpy = interceptFetch({
        '/mlflow/traces/get?': getTraceNotSupported,
        '/mlflow/traces/batchGet?': () => new Response('{}'),
      });

      try {
        await expect(client.getTrace(traceId)).rejects.toThrow(
          `Trace with ID ${traceId} is not found.`,
        );
      } finally {
        fetchSpy.mockRestore();
      }
    });

    it('should not fall back to batchGet when the get endpoint fails for another reason', async () => {
      const traceId = await exportTraceWithoutArtifact();
      const fetchSpy = interceptFetch({
        '/mlflow/traces/get?': () =>
          new Response(
            JSON.stringify({
              error_code: 'RESOURCE_DOES_NOT_EXIST',
              message: `Trace with ID ${traceId} is not fully exported yet, please try again later.`,
            }),
            { status: 404 },
          ),
      });

      try {
        await expect(client.getTrace(traceId)).rejects.toThrow(/is not fully exported yet/);
        expect(requestedUrls(fetchSpy)).not.toContainEqual(expect.stringContaining('batchGet'));
      } finally {
        fetchSpy.mockRestore();
      }
    });
  });

  describe('logFeedback', () => {
    const experimentLocation = () => ({
      type: TraceLocationType.MLFLOW_EXPERIMENT,
      mlflowExperiment: {
        experimentId: experimentId,
      },
    });

    it('logs feedback and preserves it on getTraceInfo', async () => {
      const traceId = randomUUID();
      await client.createTrace(
        new TraceInfo({
          traceId,
          traceLocation: experimentLocation(),
          state: TraceState.OK,
          requestTime: 1000,
        }),
      );

      const created = await client.logFeedback({
        traceId,
        name: 'correctness',
        value: true,
        source: { sourceType: 'HUMAN', sourceId: 'reviewer@example.com' },
        rationale: 'Matches the expected fact',
        metadata: { suite: 'typescript' },
      });

      expect(created).toBeInstanceOf(Feedback);
      expect(created.name).toBe('correctness');
      expect(created.value).toBe(true);
      expect(created.assessmentId).toBeDefined();

      const retrieved = await client.getTraceInfo(traceId);
      expect(retrieved.assessments.length).toBeGreaterThanOrEqual(1);
      const feedback = retrieved.assessments.find(
        (assessment) => assessment instanceof Feedback && assessment.name === 'correctness',
      ) as Feedback | undefined;
      expect(feedback).toBeDefined();
      expect(feedback?.value).toBe(true);
      expect(feedback?.source.sourceType).toBe('HUMAN');
    });

    it('rejects missing value and error', async () => {
      await expect(client.logFeedback({ traceId: randomUUID(), name: 'empty' })).rejects.toThrow(
        /logFeedback requires/,
      );
    });

    it('rejects invalid source type', async () => {
      await expect(
        client.logFeedback({
          traceId: randomUUID(),
          name: 'bad-source',
          value: true,
          source: { sourceType: 'ROBOT' as 'HUMAN', sourceId: 'bot' },
        }),
      ).rejects.toThrow(/Invalid assessment source type/);
    });
  });

  describe('searchTraces', () => {
    const experimentLocation = () => ({
      type: TraceLocationType.MLFLOW_EXPERIMENT,
      mlflowExperiment: {
        experimentId: experimentId,
      },
    });

    it('should search traces by location and page through results', async () => {
      const firstTraceId = randomUUID();
      const secondTraceId = randomUUID();
      const testFilterTag = randomUUID();
      await client.createTrace(
        new TraceInfo({
          traceId: firstTraceId,
          traceLocation: experimentLocation(),
          state: TraceState.OK,
          requestTime: 1000,
          tags: { searchTracesPagination: testFilterTag },
        }),
      );
      await client.createTrace(
        new TraceInfo({
          traceId: secondTraceId,
          traceLocation: experimentLocation(),
          state: TraceState.OK,
          requestTime: 2000,
          tags: { searchTracesPagination: testFilterTag },
        }),
      );

      const firstPage = await client.searchTraces({
        locations: [experimentLocation()],
        filter: `tags.searchTracesPagination = '${testFilterTag}'`,
        maxResults: 1,
        orderBy: ['timestamp_ms DESC'],
        includeSpans: false,
      });

      expect(firstPage.traces).toHaveLength(1);
      expect(firstPage.traces[0]).toBeInstanceOf(Trace);
      expect(firstPage.traces[0].info).toBeInstanceOf(TraceInfo);
      expect([firstTraceId, secondTraceId]).toContain(firstPage.traces[0].info.traceId);
      expect(firstPage.nextPageToken).toBeDefined();

      const secondPage = await client.searchTraces({
        locations: [experimentLocation()],
        filter: `tags.searchTracesPagination = '${testFilterTag}'`,
        maxResults: 1,
        orderBy: ['timestamp_ms DESC'],
        pageToken: firstPage.nextPageToken,
        includeSpans: false,
      });

      const returnedTraceIds = [
        firstPage.traces[0].info.traceId,
        ...secondPage.traces.map((trace) => trace.info.traceId),
      ];
      expect(returnedTraceIds).toEqual(expect.arrayContaining([firstTraceId, secondTraceId]));
    });

    it('should search traces with a filter', async () => {
      const matchingTraceId = randomUUID();
      const otherTraceId = randomUUID();
      await client.createTrace(
        new TraceInfo({
          traceId: matchingTraceId,
          traceLocation: experimentLocation(),
          state: TraceState.OK,
          requestTime: 1000,
          tags: { searchTracesFilter: 'match' },
        }),
      );
      await client.createTrace(
        new TraceInfo({
          traceId: otherTraceId,
          traceLocation: experimentLocation(),
          state: TraceState.OK,
          requestTime: 2000,
          tags: { searchTracesFilter: 'skip' },
        }),
      );

      const result = await client.searchTraces({
        locations: [experimentLocation()],
        filter: "tags.searchTracesFilter = 'match'",
        maxResults: 10,
        includeSpans: false,
      });

      expect(result.traces.map((trace) => trace.info.traceId)).toContain(matchingTraceId);
      expect(result.traces.map((trace) => trace.info.traceId)).not.toContain(otherTraceId);
    });

    it('should fetch span data for each trace by default', async () => {
      mlflow.init({ trackingUri: TEST_TRACKING_URI, experimentId });
      const span = mlflow.startSpan({ name: 'search-traces-span' });
      span.setInputs({ question: 'What is MLflow?' });
      span.end();
      await mlflow.flushTraces();

      const result = await client.searchTraces({
        locations: [experimentLocation()],
      });

      expect(result.traces).toHaveLength(1);
      const trace = result.traces[0];
      expect(trace).toBeInstanceOf(Trace);
      expect(trace.info.traceId).toBe(span.traceId);
      expect(trace.data.spans).toHaveLength(1);
      expect(trace.data.spans[0].name).toBe('search-traces-span');
    });

    it('should return a tracking-store trace whose trace data artifact is missing', async () => {
      const traceId = await exportTraceWithoutArtifact();

      const result = await client.searchTraces({
        locations: [experimentLocation()],
      });

      expect(result.traces.map((trace) => trace.info.traceId)).toEqual([traceId]);
      const [span] = result.traces[0].data.spans;
      expect(span.name).toBe('tracking-store-span');
      expect(span.inputs).toEqual({ question: 'What is MLflow?' });
      expect(span.outputs).toEqual({ answer: 'An ML platform' });
    });

    it('should add the spans that a tracking-store trace has in the artifact', async () => {
      const traceId = await exportTraceWithoutArtifact();
      await uploadArtifactSpans(traceId);

      const result = await client.searchTraces({
        locations: [experimentLocation()],
      });

      expect(result.traces.map((trace) => trace.info.traceId)).toEqual([traceId]);
      expect(result.traces[0].data.spans.map((span) => span.name)).toEqual([
        'tracking-store-span',
        'artifact-only-span',
      ]);
    });

    it('should read a trace that the tracking server leaves out as incomplete from the artifact', async () => {
      // The tracking store has one of the two spans that the trace metadata of each trace
      // announces. Only the first trace has an artifact, which holds both spans.
      const traceIdWithArtifact = await exportTraceWithoutArtifact();
      await uploadArtifactSpans(traceIdWithArtifact);
      await announceSpanCount(traceIdWithArtifact, 2);
      const traceIdWithoutArtifact = await exportTraceWithoutArtifact();
      await announceSpanCount(traceIdWithoutArtifact, 2);
      const batchGetResponse = await fetch(
        `${TEST_TRACKING_URI}/api/3.0/mlflow/traces/batchGet?trace_ids=${traceIdWithArtifact}&trace_ids=${traceIdWithoutArtifact}`,
      );
      expect(await batchGetResponse.json()).toEqual({});

      const result = await client.searchTraces({
        locations: [experimentLocation()],
      });

      expect(result.traces.map((trace) => trace.info.traceId)).toEqual([traceIdWithArtifact]);
      expect(result.traces[0].data.spans.map((span) => span.name)).toEqual([
        'artifact-only-span',
        'copy-of-tracking-store-span',
      ]);
    });

    it('should keep the search order of traces read from the tracking server and from artifacts', async () => {
      const olderArtifactTraceId = await createArtifactOnlyTrace(1000);
      const trackingStoreTraceId = await exportTraceWithoutArtifact();
      const newerArtifactTraceId = await createArtifactOnlyTrace(Date.now() + 60_000);

      const result = await client.searchTraces({
        locations: [experimentLocation()],
        orderBy: ['timestamp_ms ASC'],
      });

      expect(result.traces.map((trace) => trace.info.traceId)).toEqual([
        olderArtifactTraceId,
        trackingStoreTraceId,
        newerArtifactTraceId,
      ]);
      expect(result.traces.map((trace) => trace.data.spans[0].name)).toEqual([
        'artifact-span',
        'tracking-store-span',
        'artifact-span',
      ]);
    });

    it('should fetch tracking-store traces from the tracking server in batches', async () => {
      const traceIds: string[] = [];
      for (let i = 0; i < 11; i++) {
        traceIds.push(await exportTraceWithoutArtifact());
      }
      const fetchSpy = jest.spyOn(global, 'fetch');

      try {
        const result = await client.searchTraces({
          locations: [experimentLocation()],
        });

        expect(result.traces.map((trace) => trace.info.traceId).sort()).toEqual(traceIds.sort());
        expect(result.traces.every((trace) => trace.data.spans.length === 1)).toBe(true);
        const batchSizes = requestedUrls(fetchSpy)
          .filter((url) => url.includes('/mlflow/traces/batchGet?'))
          .map((url) => new URL(url).searchParams.getAll('trace_ids').length);
        expect(batchSizes).toEqual([10, 1]);
      } finally {
        fetchSpy.mockRestore();
      }
    });

    /**
     * Answer the batchGet request for a single trace with `status`, and send the other
     * requests to the tracking server. With eleven tracking-store traces, that is the second
     * of the two batches.
     */
    const failBatchOfOne = (status: number) => {
      const realFetch = global.fetch;
      return jest.spyOn(global, 'fetch').mockImplementation((input, init) => {
        const url = input instanceof Request ? input.url : String(input);
        const isBatchOfOne =
          url.includes('/mlflow/traces/batchGet?') &&
          new URL(url).searchParams.getAll('trace_ids').length === 1;
        return isBatchOfOne
          ? Promise.resolve(new Response('Service unavailable', { status }))
          : realFetch(input, init);
      });
    };

    it('should keep the other traces when the request for one batch fails temporarily', async () => {
      const artifactOnlyTraceId = await createArtifactOnlyTrace();
      for (let i = 0; i < 11; i++) {
        await exportTrace();
      }
      const { traces: found } = await client.searchTraces({
        locations: [experimentLocation()],
        includeSpans: false,
      });
      const fetchSpy = failBatchOfOne(503);
      const warnSpy = jest.spyOn(console, 'warn').mockImplementation();

      try {
        const result = await client.searchTraces({
          locations: [experimentLocation()],
        });

        expect(found).toHaveLength(12);
        expect(result.traces.map((trace) => trace.info.traceId)).toEqual(
          found.map((trace) => trace.info.traceId),
        );
        expect(result.traces.map((trace) => trace.data.spans.map((span) => span.name))).toEqual(
          found.map((trace) => [
            trace.info.traceId === artifactOnlyTraceId ? 'artifact-span' : 'exported-span',
          ]),
        );
        expect(warnSpy.mock.calls).toEqual([
          [
            'Failed to get the spans of 1 traces from the tracking server. 1 of them were read from the trace artifact, and 0 were left out of the search result:',
            expect.objectContaining({ status: 503 }),
          ],
        ]);
      } finally {
        fetchSpy.mockRestore();
        warnSpy.mockRestore();
      }
    });

    it('should fail when the tracking server does not authorize the request for one batch', async () => {
      for (let i = 0; i < 11; i++) {
        await exportTrace();
      }
      const fetchSpy = failBatchOfOne(403);

      try {
        await expect(
          client.searchTraces({ locations: [experimentLocation()] }),
        ).rejects.toMatchObject({ status: 403 });
      } finally {
        fetchSpy.mockRestore();
      }
    });

    it('should return metadata-only traces with empty span data when includeSpans is false', async () => {
      const traceId = randomUUID();
      await client.createTrace(
        new TraceInfo({
          traceId: traceId,
          traceLocation: experimentLocation(),
          state: TraceState.OK,
          requestTime: 1000,
        }),
      );

      const result = await client.searchTraces({
        locations: [experimentLocation()],
        includeSpans: false,
      });

      expect(result.traces).toHaveLength(1);
      expect(result.traces[0].info.traceId).toBe(traceId);
      expect(result.traces[0].data.spans).toEqual([]);
    });

    it('should skip traces whose span data cannot be downloaded', async () => {
      // createTrace registers trace metadata without uploading span data,
      // so the span-data download fails and the trace is dropped.
      await client.createTrace(
        new TraceInfo({
          traceId: randomUUID(),
          traceLocation: experimentLocation(),
          state: TraceState.OK,
          requestTime: 1000,
        }),
      );

      const result = await client.searchTraces({
        locations: [experimentLocation()],
      });

      expect(result.traces).toEqual([]);
    });

    it('should warn and drop only the traces whose span data download fails', async () => {
      const failingTraceId = randomUUID();
      const okTraceId = randomUUID();
      for (const traceId of [failingTraceId, okTraceId]) {
        await client.createTrace(
          new TraceInfo({
            traceId: traceId,
            traceLocation: experimentLocation(),
            state: TraceState.OK,
            requestTime: 1000,
          }),
        );
      }

      const { artifactsClient } = client as unknown as { artifactsClient: ArtifactsClient };
      const downloadSpy = jest
        .spyOn(artifactsClient, 'downloadTraceData')
        .mockImplementation((traceInfo) =>
          traceInfo.traceId === failingTraceId
            ? Promise.reject(new Error('download failed'))
            : Promise.resolve(new TraceData([])),
        );
      const warnSpy = jest.spyOn(console, 'warn').mockImplementation();

      try {
        const result = await client.searchTraces({
          locations: [experimentLocation()],
        });

        expect(result.traces.map((trace) => trace.info.traceId)).toEqual([okTraceId]);
        expect(warnSpy).toHaveBeenCalledWith(
          `Failed to download trace data for trace ${failingTraceId}:`,
          expect.any(Error),
        );
      } finally {
        downloadSpy.mockRestore();
        warnSpy.mockRestore();
      }
    });

    it('should return an empty result when no traces match', async () => {
      const result = await client.searchTraces({
        locations: [experimentLocation()],
        filter: "tags.searchTracesFilter = 'missing'",
        maxResults: 10,
      });

      expect(result.traces).toEqual([]);
      expect(result.nextPageToken).toBeUndefined();
    });

    it('should reject search without locations', async () => {
      await expect(client.searchTraces({ locations: [] })).rejects.toThrow(
        'At least one location must be specified for searching traces.',
      );
    });

    it('should reject search when locations is omitted', async () => {
      // Plain-JS callers can omit locations despite the required type.
      await expect(client.searchTraces({} as SearchTracesOptions)).rejects.toThrow(
        'At least one location must be specified for searching traces.',
      );
    });
  });

  describe('getExperimentByName', () => {
    it('should retrieve an existing experiment by name', async () => {
      const experiment = await client.getExperimentByName(
        `test-experiment-${Date.now()}-${Math.random().toString(36).substring(2, 15)}`,
      );

      expect(experiment).toBeNull();

      const createdName = `lookup-experiment-${Date.now()}-${Math.random().toString(36).substring(2, 15)}`;
      const createdId = await client.createExperiment(createdName);
      try {
        const found = await client.getExperimentByName(createdName);
        expect(found).toEqual({
          experimentId: createdId,
          name: createdName,
        });
      } finally {
        await client.deleteExperiment(createdId);
      }
    });
  });
});

describe('MlflowClient with a workspace', () => {
  it('should send the workspace header when it reads spans from the tracking server', async () => {
    const workspace = 'team-a';
    const authProvider: AuthProvider = {
      getHost: () => TEST_TRACKING_URI,
      getHeadersProvider: () => () => Promise.resolve({ 'X-MLFLOW-WORKSPACE': workspace }),
      getDatabricksToken: () => undefined,
    };
    const client = new MlflowClient({ trackingUri: TEST_TRACKING_URI, authProvider });
    const location = {
      type: TraceLocationType.MLFLOW_EXPERIMENT,
      mlflowExperiment: { experimentId: '1' },
    };
    const traceInfo = new TraceInfo({
      traceId: 'tr-0123456789abcdef0123456789abcdef',
      traceLocation: location,
      state: TraceState.OK,
      requestTime: 1000,
      tags: { [TraceTagKey.SPANS_LOCATION]: SpansLocation.TRACKING_STORE },
    }).toJson();
    const tracesUrl = `${TEST_TRACKING_URI}/api/3.0/mlflow/traces`;
    const responses: Record<string, () => Response> = {
      [`${tracesUrl}/${traceInfo.trace_id}`]: () =>
        new Response(JSON.stringify({ trace: { trace_info: traceInfo } })),
      // Answer as a server without the get endpoint, so that the fallback is requested as well.
      [`${tracesUrl}/get?trace_id=${traceInfo.trace_id}`]: getTraceNotSupported,
      [`${tracesUrl}/batchGet?trace_ids=${traceInfo.trace_id}`]: () =>
        new Response(JSON.stringify({ traces: [{ trace_info: traceInfo, spans: [] }] })),
      [`${tracesUrl}/search`]: () => new Response(JSON.stringify({ traces: [traceInfo] })),
    };
    const fetchSpy = jest
      .spyOn(global, 'fetch')
      .mockImplementation((input) => Promise.resolve(responses[String(input)]()));

    try {
      await client.getTrace(traceInfo.trace_id);
      await client.searchTraces({ locations: [location] });

      const requests = fetchSpy.mock.calls.map(([input, init]) => ({
        url: String(input),
        workspace: (init?.headers as Record<string, string>)['X-MLFLOW-WORKSPACE'],
      }));
      expect(requests).toEqual([
        { url: `${tracesUrl}/${traceInfo.trace_id}`, workspace },
        { url: `${tracesUrl}/get?trace_id=${traceInfo.trace_id}`, workspace },
        { url: `${tracesUrl}/batchGet?trace_ids=${traceInfo.trace_id}`, workspace },
        { url: `${tracesUrl}/search`, workspace },
        { url: `${tracesUrl}/batchGet?trace_ids=${traceInfo.trace_id}`, workspace },
      ]);
    } finally {
      fetchSpy.mockRestore();
    }
  });
});

describe('MlflowClient with an s3:// artifact location', () => {
  const hexTraceId = '0123456789abcdef0123456789abcdef';
  const traceId = `tr-${hexTraceId}`;
  const rootSpanId = '1111111111111111';
  const childSpanId = '2222222222222222';
  const secondChildSpanId = '3333333333333333';
  const thirdChildSpanId = '4444444444444444';
  const artifactLocation = `s3://my-bucket/1/traces/${traceId}/artifacts`;
  const location = {
    type: TraceLocationType.MLFLOW_EXPERIMENT,
    mlflowExperiment: { experimentId: '1' },
  };
  const traceInfo = new TraceInfo({
    traceId,
    traceLocation: location,
    state: TraceState.OK,
    requestTime: 1000,
    tags: {
      [TraceTagKey.SPANS_LOCATION]: SpansLocation.TRACKING_STORE,
      [TraceTagKey.MLFLOW_ARTIFACT_LOCATION]: artifactLocation,
    },
  }).toJson();
  // The tracking store has the child span, which another writer sent before the root span.
  const storedTrace = {
    trace_info: traceInfo,
    spans: [
      {
        trace_id: encodeTraceIdToBase64(hexTraceId),
        span_id: encodeSpanIdToBase64(childSpanId),
        parent_span_id: encodeSpanIdToBase64(rootSpanId),
        name: 'child-span',
        // The clock of its writer is behind, so the span starts before the root span.
        start_time_unix_nano: 500_000_000,
        end_time_unix_nano: 3_000_000_000,
        attributes: [{ key: 'mlflow.traceRequestId', value: { string_value: traceId } }],
        status: { code: 'STATUS_CODE_OK' },
      },
    ],
  };
  const artifactSpan = (name: string, spanId: string, parentId: string | null, startTime: bigint) =>
    Span.fromJson({
      trace_id: encodeTraceIdToBase64(hexTraceId),
      span_id: encodeSpanIdToBase64(spanId),
      parent_span_id: parentId == null ? '' : encodeSpanIdToBase64(parentId),
      name,
      start_time_unix_nano: startTime,
      end_time_unix_nano: 4_000_000_000n,
      status: { code: 'STATUS_CODE_OK', message: '' },
      attributes: { 'mlflow.traceRequestId': traceId },
      events: [],
    });
  // The tracking server did not accept the root span and two later child spans, so the
  // exporter wrote them to S3. The copy of the child span stands for a span that both places
  // hold.
  const tracesJson = JSONBig.stringify(
    new TraceData([
      artifactSpan('third-child-span', thirdChildSpanId, rootSpanId, 3_000_000_000n),
      artifactSpan('copy-of-child-span', childSpanId, rootSpanId, 500_000_000n),
      artifactSpan('second-child-span', secondChildSpanId, rootSpanId, 2_000_000_000n),
      artifactSpan('root-span', rootSpanId, null, 1_000_000_000n),
    ]).toJson(),
  );

  const tracesUrl = `${TEST_TRACKING_URI}/api/3.0/mlflow/traces`;
  const getTraceUrl = `${tracesUrl}/get?trace_id=${traceId}`;
  const batchGetUrl = `${tracesUrl}/batchGet?trace_ids=${traceId}`;
  const json =
    (body: unknown, status: number = 200) =>
    () =>
      new Response(JSON.stringify(body), { status });
  // The answer of the tracking server for a trace of which it stores fewer spans than the
  // trace metadata announces.
  const traceNotFullyExported = json(
    {
      error_code: 'RESOURCE_DOES_NOT_EXIST',
      message: `Trace with ID ${traceId} is not fully exported yet, please try again later.`,
    },
    404,
  );

  let client: MlflowClient;
  let responses: Record<string, () => Response>;

  beforeEach(() => {
    const authProvider = createAuthProvider({ trackingUri: TEST_TRACKING_URI });
    client = new MlflowClient({ trackingUri: TEST_TRACKING_URI, authProvider });
    responses = {
      [`${tracesUrl}/${traceId}`]: json({ trace: { trace_info: traceInfo } }),
      [getTraceUrl]: json({ trace: storedTrace }),
      [batchGetUrl]: json({ traces: [storedTrace] }),
      [`${tracesUrl}/search`]: json({ traces: [traceInfo] }),
    };
    // A response function that throws stands for a request that gets no answer.
    jest
      .spyOn(global, 'fetch')
      .mockImplementation((input) => new Promise((resolve) => resolve(responses[String(input)]())));
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('should add the spans that the exporter wrote to traces.json', async () => {
    const getTextSpy = jest
      .spyOn(S3ArtifactStore.prototype, 'getText')
      .mockResolvedValue(tracesJson);

    const trace = await client.getTrace(traceId);
    const { traces } = await client.searchTraces({ locations: [location] });

    expect(traces).toHaveLength(1);
    for (const found of [trace, traces[0]]) {
      // Each span once, the root span first and the others by start time.
      expect(found.data.spans.map((span) => [span.name, span.spanId])).toEqual([
        ['root-span', rootSpanId],
        ['child-span', childSpanId],
        ['second-child-span', secondChildSpanId],
        ['third-child-span', thirdChildSpanId],
      ]);
    }
    expect(getTextSpy.mock.calls).toEqual([
      [artifactLocation, 'traces.json'],
      [artifactLocation, 'traces.json'],
    ]);
  });

  it('should return the spans of the tracking server when traces.json cannot be read', async () => {
    jest
      .spyOn(S3ArtifactStore.prototype, 'getText')
      .mockRejectedValue(new Error('Could not load credentials from any providers'));
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation();

    const trace = await client.getTrace(traceId);
    const { traces } = await client.searchTraces({ locations: [location] });

    expect(traces).toHaveLength(1);
    for (const found of [trace, traces[0]]) {
      expect(found.data.spans.map((span) => span.name)).toEqual(['child-span']);
    }
    expect(warnSpy).not.toHaveBeenCalled();
  });

  it('should read a trace that the tracking server reports as incomplete from traces.json', async () => {
    responses[getTraceUrl] = traceNotFullyExported;
    responses[batchGetUrl] = json({});
    jest.spyOn(S3ArtifactStore.prototype, 'getText').mockResolvedValue(tracesJson);
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation();

    const trace = await client.getTrace(traceId);
    const { traces } = await client.searchTraces({ locations: [location] });

    expect(traces).toHaveLength(1);
    for (const found of [trace, traces[0]]) {
      expect(found.info.traceId).toBe(traceId);
      // The spans of traces.json as they are in it, without the span of the tracking server.
      expect(found.data.spans.map((span) => span.name)).toEqual([
        'third-child-span',
        'copy-of-child-span',
        'second-child-span',
        'root-span',
      ]);
    }
    // The answer is not a failure of the server, so there is nothing to warn about.
    expect(warnSpy).not.toHaveBeenCalled();
  });

  it('should read a trace that the batchGet fallback does not return from traces.json', async () => {
    responses[getTraceUrl] = getTraceNotSupported;
    responses[batchGetUrl] = json({});
    jest.spyOn(S3ArtifactStore.prototype, 'getText').mockResolvedValue(tracesJson);

    const trace = await client.getTrace(traceId);

    expect(trace.data.spans.map((span) => span.name)).toEqual([
      'third-child-span',
      'copy-of-child-span',
      'second-child-span',
      'root-span',
    ]);
  });

  it('should not return a trace that the tracking server reports as incomplete when traces.json cannot be read', async () => {
    responses[getTraceUrl] = traceNotFullyExported;
    responses[batchGetUrl] = json({});
    jest
      .spyOn(S3ArtifactStore.prototype, 'getText')
      .mockRejectedValue(new Error('Could not load credentials from any providers'));

    await expect(client.getTrace(traceId)).rejects.toMatchObject({
      name: 'MlflowHttpError',
      status: 404,
      message: expect.stringContaining('is not fully exported yet'),
    });
    const { traces } = await client.searchTraces({ locations: [location] });
    expect(traces).toEqual([]);
  });

  it.each([
    ['does not authenticate', 401, 'UNAUTHENTICATED', 'Missing credentials'],
    ['does not authorize', 403, 'PERMISSION_DENIED', 'Permission denied'],
    [
      'does not find the trace for',
      404,
      'RESOURCE_DOES_NOT_EXIST',
      `Trace with ID ${traceId} is not found.`,
    ],
    ['rejects', 400, 'INVALID_PARAMETER_VALUE', 'Invalid trace ID'],
  ])(
    'should not read traces.json when the tracking server %s the request for the spans',
    async (_, status, errorCode, message) => {
      const errorResponse = json({ error_code: errorCode, message }, status);
      responses[getTraceUrl] = errorResponse;
      responses[batchGetUrl] = errorResponse;
      jest.spyOn(S3ArtifactStore.prototype, 'getText').mockResolvedValue(tracesJson);
      const warnSpy = jest.spyOn(console, 'warn').mockImplementation();

      await expect(client.getTrace(traceId)).rejects.toMatchObject({ status, errorCode });
      await expect(client.searchTraces({ locations: [location] })).rejects.toMatchObject({
        status,
        errorCode,
      });
      expect(warnSpy).not.toHaveBeenCalled();
    },
  );

  // Failures that say nothing about the trace: the same request can succeed later.
  const temporaryFailures: Array<[string, () => Response, string]> = [
    [
      'answers the request for the spans with 503',
      json({ error_code: 'TEMPORARILY_UNAVAILABLE', message: 'Service unavailable' }, 503),
      'HTTP 503',
    ],
    [
      'answers the request for the spans with 500',
      json({ error_code: 'INTERNAL_ERROR', message: 'The database is not reachable' }, 500),
      'HTTP 500',
    ],
    [
      'answers the request for the spans with 429',
      json({ error_code: 'RESOURCE_EXHAUSTED', message: 'Too many requests' }, 429),
      'HTTP 429',
    ],
    [
      'answers the request for the spans with 408',
      json({ error_code: 'DEADLINE_EXCEEDED', message: 'Request timeout' }, 408),
      'HTTP 408',
    ],
    [
      'does not answer the request for the spans',
      () => {
        throw new TypeError('fetch failed');
      },
      'API request failed: fetch failed',
    ],
  ];

  it.each(temporaryFailures)(
    'should read a trace from traces.json when the tracking server %s',
    async (_, failure, errorMessage) => {
      responses[getTraceUrl] = failure;
      responses[batchGetUrl] = failure;
      jest.spyOn(S3ArtifactStore.prototype, 'getText').mockResolvedValue(tracesJson);
      const warnSpy = jest.spyOn(console, 'warn').mockImplementation();

      const trace = await client.getTrace(traceId);
      const { traces } = await client.searchTraces({ locations: [location] });

      expect(traces).toHaveLength(1);
      for (const found of [trace, traces[0]]) {
        expect(found.info.traceId).toBe(traceId);
        expect(found.data.spans.map((span) => span.name)).toEqual([
          'third-child-span',
          'copy-of-child-span',
          'second-child-span',
          'root-span',
        ]);
      }
      expect(warnSpy.mock.calls).toEqual([
        [
          `Failed to get the spans of trace ${traceId} from the tracking server, so they were read from the trace artifact:`,
          expect.objectContaining({ message: expect.stringContaining(errorMessage) }),
        ],
        [
          'Failed to get the spans of 1 traces from the tracking server. 1 of them were read from the trace artifact, and 0 were left out of the search result:',
          expect.objectContaining({ message: expect.stringContaining(errorMessage) }),
        ],
      ]);
    },
  );

  it.each(temporaryFailures)(
    'should not return a trace when the tracking server %s and traces.json cannot be read',
    async (_, failure, errorMessage) => {
      responses[getTraceUrl] = failure;
      responses[batchGetUrl] = failure;
      jest
        .spyOn(S3ArtifactStore.prototype, 'getText')
        .mockRejectedValue(new Error('Could not load credentials from any providers'));
      const warnSpy = jest.spyOn(console, 'warn').mockImplementation();

      await expect(client.getTrace(traceId)).rejects.toThrow(errorMessage);
      const { traces } = await client.searchTraces({ locations: [location] });

      expect(traces).toEqual([]);
      expect(warnSpy.mock.calls).toEqual([
        [
          'Failed to get the spans of 1 traces from the tracking server. 0 of them were read from the trace artifact, and 1 were left out of the search result:',
          expect.objectContaining({ message: expect.stringContaining(errorMessage) }),
        ],
      ]);
    },
  );

  it('should read a trace from traces.json when the batchGet fallback fails temporarily', async () => {
    responses[getTraceUrl] = getTraceNotSupported;
    responses[batchGetUrl] = temporaryFailures[0][1];
    const getTextSpy = jest
      .spyOn(S3ArtifactStore.prototype, 'getText')
      .mockResolvedValue(tracesJson);
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation();

    const trace = await client.getTrace(traceId);

    expect(trace.data.spans.map((span) => span.name)).toEqual([
      'third-child-span',
      'copy-of-child-span',
      'second-child-span',
      'root-span',
    ]);
    expect(warnSpy).toHaveBeenCalledTimes(1);

    // Without a readable traces.json, the error is the one of the failed request.
    getTextSpy.mockRejectedValue(new Error('Could not load credentials from any providers'));
    await expect(client.getTrace(traceId)).rejects.toMatchObject({ status: 503 });
  });
});

describe('MlflowClient with a Databricks tracking URI', () => {
  it('should read spans from the artifact even when the spans location tag is set', async () => {
    const host = 'https://example.cloud.databricks.com';
    const authProvider: AuthProvider = {
      getHost: () => host,
      getHeadersProvider: () => () => Promise.resolve({}),
      getDatabricksToken: () => undefined,
    };
    const client = new MlflowClient({ trackingUri: 'databricks', authProvider });
    const location = {
      type: TraceLocationType.MLFLOW_EXPERIMENT,
      mlflowExperiment: { experimentId: '1' },
    };
    const traceInfo = new TraceInfo({
      traceId: 'tr-0123456789abcdef0123456789abcdef',
      traceLocation: location,
      state: TraceState.OK,
      requestTime: 1000,
      tags: { [TraceTagKey.SPANS_LOCATION]: SpansLocation.TRACKING_STORE },
    }).toJson();
    const fetchSpy = jest
      .spyOn(global, 'fetch')
      .mockImplementation((input) =>
        Promise.resolve(
          new Response(
            JSON.stringify(
              String(input).endsWith('/traces/search')
                ? { traces: [traceInfo] }
                : { trace: { trace_info: traceInfo } },
            ),
          ),
        ),
      );
    const { artifactsClient } = client as unknown as { artifactsClient: ArtifactsClient };
    const traceData = new TraceData([]);
    const downloadSpy = jest
      .spyOn(artifactsClient, 'downloadTraceData')
      .mockResolvedValue(traceData);

    try {
      const trace = await client.getTrace(traceInfo.trace_id);
      const { traces } = await client.searchTraces({ locations: [location] });

      expect(trace.data).toBe(traceData);
      expect(traces.map((found) => found.data)).toEqual([traceData]);
      expect(downloadSpy).toHaveBeenCalledTimes(2);
      expect(requestedUrls(fetchSpy)).toEqual([
        `${host}/api/3.0/mlflow/traces/${traceInfo.trace_id}`,
        `${host}/api/3.0/mlflow/traces/search`,
      ]);
    } finally {
      fetchSpy.mockRestore();
      downloadSpy.mockRestore();
    }
  });
});
