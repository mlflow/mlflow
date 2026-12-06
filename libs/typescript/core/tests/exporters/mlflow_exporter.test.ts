import type { ReadableSpan } from '@opentelemetry/sdk-trace-base';
import { MlflowSpanExporter } from '../../src/exporters/mlflow';
import { serializeSpansToOtlpBytes } from '../../src/exporters/otlp';
import { InMemoryTraceManager } from '../../src/core/trace_manager';
import { getConfig } from '../../src/core/config';
import { MlflowHttpError } from '../../src/clients/utils';
import { MAX_OTLP_REQUEST_BYTES } from '../../src/core/constants';

jest.mock('../../src/exporters/otlp', () => {
  const actual = jest.requireActual<typeof import('../../src/exporters/otlp')>(
    '../../src/exporters/otlp',
  );
  return { ...actual, serializeSpansToOtlpBytes: jest.fn() };
});

jest.mock('../../src/core/trace_manager', () => {
  const instance = {
    popTrace: jest.fn(() => ({
      info: {
        traceId: 'tr-abc',
        traceLocation: {
          type: 'MLFLOW_EXPERIMENT',
          mlflowExperiment: { experimentId: 'exp-1' },
        },
        tags: {},
        traceMetadata: {},
        assessments: [],
      },
      data: { spans: [{ _span: { name: 'root-span' } }] },
    })),
    lastActiveTraceId: null,
  };
  return { InMemoryTraceManager: { getInstance: () => instance } };
});

const popTraceMock = (InMemoryTraceManager.getInstance() as unknown as { popTrace: jest.Mock })
  .popTrace;

jest.mock('../../src/core/config', () => ({
  getConfig: jest.fn(() => ({ experimentId: 'exp-1', trackingUri: 'http://localhost:5000' })),
}));

const mockedGetConfig = getConfig as jest.MockedFunction<typeof getConfig>;
const mockedSerialize = serializeSpansToOtlpBytes as jest.MockedFunction<
  typeof serializeSpansToOtlpBytes
>;

function makeRootSpan(): ReadableSpan {
  return {
    spanContext: () => ({ traceId: 'abc123', spanId: 'def456' }),
  } as unknown as ReadableSpan;
}

describe('MlflowSpanExporter', () => {
  let client: {
    createTrace: jest.Mock;
    uploadTraceData: jest.Mock;
    exportOtlpSpans: jest.Mock;
  };
  let exporter: MlflowSpanExporter;

  beforeEach(() => {
    jest.clearAllMocks();
    mockedGetConfig.mockReturnValue({
      experimentId: 'exp-1',
      trackingUri: 'http://localhost:5000',
    } as ReturnType<typeof getConfig>);
    mockedSerialize.mockReturnValue(undefined);
    client = {
      createTrace: jest.fn((info) => Promise.resolve(info)),
      uploadTraceData: jest.fn().mockResolvedValue(undefined),
      exportOtlpSpans: jest.fn().mockResolvedValue(undefined),
    };
    exporter = new MlflowSpanExporter(client as any, 'http://localhost:5000');
  });

  it('sends OTLP spans to the tracking store without waiting for the artifact upload', async () => {
    const bytes = new Uint8Array([1, 2, 3]);
    mockedSerialize.mockReturnValue(bytes);
    let finishUpload!: () => void;
    client.uploadTraceData.mockReturnValue(
      new Promise<void>((resolve) => {
        finishUpload = resolve;
      }),
    );

    exporter.export([makeRootSpan()], () => {});
    await new Promise((resolve) => setImmediate(resolve));

    // The artifact upload is still in flight, yet the spans were already sent.
    expect(client.uploadTraceData).toHaveBeenCalledTimes(1);
    expect(client.exportOtlpSpans).toHaveBeenCalledTimes(1);
    expect(client.exportOtlpSpans).toHaveBeenCalledWith('exp-1', bytes);

    finishUpload();
    await exporter.forceFlush();
  });

  it('reports the export as failed when the artifact upload fails', async () => {
    const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
    try {
      mockedSerialize.mockReturnValue(new Uint8Array([1]));
      client.uploadTraceData.mockRejectedValue(new Error('artifact store down'));

      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(client.exportOtlpSpans).toHaveBeenCalledTimes(1);
      expect(errorSpy).toHaveBeenCalledWith(
        expect.stringContaining('Failed to export trace tr-abc'),
        expect.objectContaining({ message: 'artifact store down' }),
      );
    } finally {
      errorSpy.mockRestore();
    }
  });

  it('attributes spans to the experiment persisted by createTrace', async () => {
    mockedGetConfig.mockReturnValue({
      experimentId: 'exp-config',
      trackingUri: 'http://localhost:5000',
    } as ReturnType<typeof getConfig>);
    client.createTrace.mockImplementation((info) =>
      Promise.resolve({
        ...info,
        traceLocation: {
          type: 'MLFLOW_EXPERIMENT',
          mlflowExperiment: { experimentId: 'exp-trace' },
        },
      }),
    );
    const bytes = new Uint8Array([9]);
    mockedSerialize.mockReturnValue(bytes);

    exporter.export([makeRootSpan()], () => {});
    await exporter.forceFlush();

    expect(client.exportOtlpSpans).toHaveBeenCalledWith('exp-trace', bytes);
  });

  it('skips OTLP span ingestion for Databricks tracking URIs', async () => {
    exporter = new MlflowSpanExporter(client as any, 'databricks');
    mockedSerialize.mockReturnValue(new Uint8Array([1]));

    exporter.export([makeRootSpan()], () => {});
    await exporter.forceFlush();

    expect(mockedSerialize).toHaveBeenCalled();
    expect(client.exportOtlpSpans).not.toHaveBeenCalled();
    expect(client.uploadTraceData).toHaveBeenCalledTimes(1);
  });

  it('skips OTLP span ingestion when the trace has no MLflow experiment', async () => {
    client.createTrace.mockImplementation((info) =>
      Promise.resolve({ ...info, traceLocation: { type: 'INFERENCE_TABLE' } }),
    );
    mockedSerialize.mockReturnValue(new Uint8Array([1]));

    exporter.export([makeRootSpan()], () => {});
    await exporter.forceFlush();

    expect(mockedSerialize).not.toHaveBeenCalled();
    expect(client.exportOtlpSpans).not.toHaveBeenCalled();
  });

  it('skips OTLP span ingestion when the payload exceeds the request budget', async () => {
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      mockedSerialize.mockReturnValue({
        length: MAX_OTLP_REQUEST_BYTES + 1,
      } as Uint8Array);

      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(client.exportOtlpSpans).not.toHaveBeenCalled();
      expect(warnSpy).toHaveBeenCalledWith(expect.stringContaining('exceeding the'));
    } finally {
      warnSpy.mockRestore();
    }
  });

  it('warns once and stops sending after span ingestion is reported unsupported', async () => {
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      mockedSerialize.mockReturnValue(new Uint8Array([1]));
      client.exportOtlpSpans.mockRejectedValue(new MlflowHttpError(501, 'Not Implemented', ''));

      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();
      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(client.exportOtlpSpans).toHaveBeenCalledTimes(1);
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(warnSpy).toHaveBeenCalledWith(expect.stringContaining('not supported'));
    } finally {
      warnSpy.mockRestore();
    }
  });

  it('latches when the server has no span-ingestion route', async () => {
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      mockedSerialize.mockReturnValue(new Uint8Array([1]));
      client.exportOtlpSpans.mockRejectedValue(new MlflowHttpError(404, 'Not Found', ''));

      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();
      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(client.exportOtlpSpans).toHaveBeenCalledTimes(1);
      expect(warnSpy).toHaveBeenCalledTimes(1);
    } finally {
      warnSpy.mockRestore();
    }
  });

  it('keeps sending after a 404 that is about one request, not the route', async () => {
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      mockedSerialize.mockReturnValue(new Uint8Array([1]));
      client.exportOtlpSpans.mockRejectedValue(
        new MlflowHttpError(
          404,
          'Not Found',
          JSON.stringify({ error_code: 'RESOURCE_DOES_NOT_EXIST', message: 'no such experiment' }),
        ),
      );

      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();
      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(client.exportOtlpSpans).toHaveBeenCalledTimes(2);
      expect(warnSpy).toHaveBeenCalledTimes(2);
      expect(warnSpy).toHaveBeenCalledWith(expect.stringContaining('Failed to send OTLP spans'));
    } finally {
      warnSpy.mockRestore();
    }
  });

  it('still succeeds when the span-ingestion endpoint fails', async () => {
    mockedSerialize.mockReturnValue(new Uint8Array([1]));
    client.exportOtlpSpans.mockRejectedValue(new Error('501 not supported'));

    exporter.export([makeRootSpan()], () => {});
    await expect(exporter.forceFlush()).resolves.toBeUndefined();

    expect(client.uploadTraceData).toHaveBeenCalledTimes(1);
    expect(client.exportOtlpSpans).toHaveBeenCalledTimes(1);
  });

  it('skips non-root spans', async () => {
    exporter.export(
      [
        {
          spanContext: () => ({ traceId: 'abc', spanId: 'd' }),
          parentSpanContext: { spanId: 'p' },
        } as any,
      ],
      () => {},
    );
    await exporter.forceFlush();

    expect(popTraceMock).not.toHaveBeenCalled();
    expect(client.exportOtlpSpans).not.toHaveBeenCalled();
  });

  it('does not call the ingestion endpoint when serialization yields nothing', async () => {
    mockedSerialize.mockReturnValue(undefined);

    exporter.export([makeRootSpan()], () => {});
    await exporter.forceFlush();

    expect(client.exportOtlpSpans).not.toHaveBeenCalled();
    expect(client.uploadTraceData).toHaveBeenCalledTimes(1);
  });

  describe('when the SDK cannot write to the artifact location', () => {
    const gcsLocation = 'gs://bucket/mlflow/1/traces/tr-abc/artifacts';

    beforeEach(() => {
      client.createTrace.mockImplementation((info) =>
        Promise.resolve({ ...info, tags: { 'mlflow.artifactLocation': gcsLocation } }),
      );
    });

    it('skips the artifact upload and succeeds once the spans are ingested', async () => {
      const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
      try {
        const bytes = new Uint8Array([1]);
        mockedSerialize.mockReturnValue(bytes);

        exporter.export([makeRootSpan()], () => {});
        await exporter.forceFlush();

        expect(client.uploadTraceData).not.toHaveBeenCalled();
        expect(client.exportOtlpSpans).toHaveBeenCalledWith('exp-1', bytes);
        expect(errorSpy).not.toHaveBeenCalled();
      } finally {
        errorSpy.mockRestore();
      }
    });

    it('fails with one message when the server does not accept the spans', async () => {
      const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
      const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});
      try {
        mockedSerialize.mockReturnValue(new Uint8Array([1]));
        client.exportOtlpSpans.mockRejectedValue(new MlflowHttpError(501, 'Not Implemented', ''));

        exporter.export([makeRootSpan()], () => {});
        await exporter.forceFlush();

        expect(client.uploadTraceData).not.toHaveBeenCalled();
        expect(warnSpy).not.toHaveBeenCalled();
        expect(errorSpy).toHaveBeenCalledTimes(1);
        const error = errorSpy.mock.calls[0][1] as Error;
        expect(error.message).toContain('Trace tr-abc has no span data');
        expect(error.message).toContain(`"${gcsLocation}"`);
        expect(error.message).toContain('the tracking server did not accept the spans');

        // The server latched as unsupported, so the next trace fails without another request.
        exporter.export([makeRootSpan()], () => {});
        await exporter.forceFlush();

        expect(client.exportOtlpSpans).toHaveBeenCalledTimes(1);
        expect(errorSpy).toHaveBeenCalledTimes(2);
        expect((errorSpy.mock.calls[1][1] as Error).message).toContain(
          'the tracking server does not support span ingestion',
        );
      } finally {
        errorSpy.mockRestore();
        warnSpy.mockRestore();
      }
    });

    it('fails when no spans were sent', async () => {
      const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
      try {
        mockedSerialize.mockReturnValue(undefined);

        exporter.export([makeRootSpan()], () => {});
        await exporter.forceFlush();

        expect(client.uploadTraceData).not.toHaveBeenCalled();
        expect(errorSpy).toHaveBeenCalledTimes(1);
        expect((errorSpy.mock.calls[0][1] as Error).message).toContain(
          'the spans were not sent to the tracking server',
        );
      } finally {
        errorSpy.mockRestore();
      }
    });

    it('still uploads the artifact for Databricks tracking URIs', async () => {
      exporter = new MlflowSpanExporter(client as any, 'databricks');

      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(client.uploadTraceData).toHaveBeenCalledTimes(1);
    });

    it('uses the tracking URI it was built with, not the current config', async () => {
      exporter = new MlflowSpanExporter(client as any, 'databricks');
      mockedGetConfig.mockReturnValue({
        experimentId: 'exp-1',
        trackingUri: 'http://localhost:5000',
      } as ReturnType<typeof getConfig>);
      mockedSerialize.mockReturnValue(new Uint8Array([1]));

      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(mockedSerialize).toHaveBeenCalledWith(expect.anything(), 'databricks');
      expect(client.uploadTraceData).toHaveBeenCalledTimes(1);
      expect(client.exportOtlpSpans).not.toHaveBeenCalled();
    });
  });

  describe('when the artifact location is an s3:// URI', () => {
    const s3Location = 's3://bucket/mlflow/1/traces/tr-abc/artifacts';
    let errorSpy: jest.SpyInstance;
    let warnSpy: jest.SpyInstance;

    beforeEach(() => {
      client.createTrace.mockImplementation((info) =>
        Promise.resolve({ ...info, tags: { 'mlflow.artifactLocation': s3Location } }),
      );
      mockedSerialize.mockReturnValue(new Uint8Array([1]));
      errorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
      warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});
    });

    afterEach(() => {
      errorSpy.mockRestore();
      warnSpy.mockRestore();
    });

    it('succeeds quietly when both the upload and the ingestion succeed', async () => {
      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(client.uploadTraceData).toHaveBeenCalledTimes(1);
      expect(client.exportOtlpSpans).toHaveBeenCalledTimes(1);
      expect(errorSpy).not.toHaveBeenCalled();
      expect(warnSpy).not.toHaveBeenCalled();
    });

    it('succeeds quietly when the upload fails but the spans are ingested', async () => {
      client.uploadTraceData.mockRejectedValue(new Error('AccessDenied'));

      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();
      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(client.uploadTraceData).toHaveBeenCalledTimes(2);
      expect(client.exportOtlpSpans).toHaveBeenCalledTimes(2);
      expect(errorSpy).not.toHaveBeenCalled();
      expect(warnSpy).not.toHaveBeenCalled();
    });

    it('succeeds with the best-effort warning when only the upload succeeds', async () => {
      client.exportOtlpSpans.mockRejectedValue(new MlflowHttpError(403, 'Forbidden', ''));

      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(client.uploadTraceData).toHaveBeenCalledTimes(1);
      expect(errorSpy).not.toHaveBeenCalled();
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(warnSpy.mock.calls[0][0]).toContain('spans remain in the trace artifact only');
    });

    it('warns once when only the upload succeeds and span ingestion is unsupported', async () => {
      client.exportOtlpSpans.mockRejectedValue(new MlflowHttpError(501, 'Not Implemented', ''));

      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();
      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(client.uploadTraceData).toHaveBeenCalledTimes(2);
      expect(client.exportOtlpSpans).toHaveBeenCalledTimes(1);
      expect(errorSpy).not.toHaveBeenCalled();
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(warnSpy.mock.calls[0][0]).toContain('Span ingestion is not supported');
    });

    it('fails with one message naming both causes when both fail', async () => {
      client.uploadTraceData.mockRejectedValue(new Error('AccessDenied: Access Denied'));
      client.exportOtlpSpans.mockRejectedValue(new MlflowHttpError(501, 'Not Implemented', ''));

      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(warnSpy).not.toHaveBeenCalled();
      expect(errorSpy).toHaveBeenCalledTimes(1);
      const message = (errorSpy.mock.calls[0][1] as Error).message;
      expect(message).toContain('Trace tr-abc has no span data');
      expect(message).toContain(`"${s3Location}" failed (Error: AccessDenied: Access Denied)`);
      expect(message).toContain('the tracking server did not accept the spans');

      // The server latched as unsupported, so the next trace fails without another request.
      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(client.exportOtlpSpans).toHaveBeenCalledTimes(1);
      expect(errorSpy).toHaveBeenCalledTimes(2);
      expect((errorSpy.mock.calls[1][1] as Error).message).toContain(
        'the tracking server does not support span ingestion',
      );
    });

    it('fails when the upload fails and no spans were sent', async () => {
      client.uploadTraceData.mockRejectedValue(new Error('AccessDenied'));
      mockedSerialize.mockReturnValue(undefined);

      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(errorSpy).toHaveBeenCalledTimes(1);
      expect((errorSpy.mock.calls[0][1] as Error).message).toContain(
        'the spans were not sent to the tracking server',
      );
    });

    describe('and the server keeps the spans in the tracking store', () => {
      beforeEach(() => {
        client.createTrace.mockImplementation((info) =>
          Promise.resolve({
            ...info,
            tags: {
              'mlflow.artifactLocation': s3Location,
              'mlflow.trace.spansLocation': 'TRACKING_STORE',
            },
          }),
        );
      });

      it('skips the upload and succeeds once the spans are ingested', async () => {
        exporter.export([makeRootSpan()], () => {});
        await exporter.forceFlush();

        expect(client.uploadTraceData).not.toHaveBeenCalled();
        expect(client.exportOtlpSpans).toHaveBeenCalledTimes(1);
        expect(errorSpy).not.toHaveBeenCalled();
        expect(warnSpy).not.toHaveBeenCalled();
      });

      // The tag is about the spans stored earlier, so these must not be dropped.
      it('falls back to the upload when the server does not accept the spans', async () => {
        client.exportOtlpSpans.mockRejectedValue(new MlflowHttpError(403, 'Forbidden', ''));

        exporter.export([makeRootSpan()], () => {});
        await exporter.forceFlush();

        expect(client.exportOtlpSpans).toHaveBeenCalledTimes(1);
        expect(client.uploadTraceData).toHaveBeenCalledTimes(1);
        expect(errorSpy).not.toHaveBeenCalled();
        expect(warnSpy).toHaveBeenCalledTimes(1);
        const warning = warnSpy.mock.calls[0][0] as string;
        expect(warning).toContain('the tracking server did not accept the spans');
        expect(warning).toContain(`written to the artifact location "${s3Location}"`);
        expect(warning).toContain('mlflow.trace.spansLocation');
      });

      it('falls back to the upload when the spans are too large to send', async () => {
        mockedSerialize.mockReturnValue(new Uint8Array(MAX_OTLP_REQUEST_BYTES + 1));

        exporter.export([makeRootSpan()], () => {});
        await exporter.forceFlush();

        expect(client.exportOtlpSpans).not.toHaveBeenCalled();
        expect(client.uploadTraceData).toHaveBeenCalledTimes(1);
        expect(errorSpy).not.toHaveBeenCalled();
        expect(warnSpy).toHaveBeenCalledTimes(2);
        expect(warnSpy.mock.calls[0][0]).toContain('exceeding the');
        expect(warnSpy.mock.calls[1][0]).toContain(
          'the spans were not sent to the tracking server',
        );
      });

      it('fails with one message naming both causes when the fallback fails too', async () => {
        client.exportOtlpSpans.mockRejectedValue(new MlflowHttpError(403, 'Forbidden', ''));
        client.uploadTraceData.mockRejectedValue(new Error('AccessDenied: Access Denied'));

        exporter.export([makeRootSpan()], () => {});
        await exporter.forceFlush();

        expect(client.uploadTraceData).toHaveBeenCalledTimes(1);
        expect(warnSpy).not.toHaveBeenCalled();
        expect(errorSpy).toHaveBeenCalledTimes(1);
        const message = (errorSpy.mock.calls[0][1] as Error).message;
        expect(message).toContain('Spans of trace tr-abc were not stored');
        expect(message).toContain('the tracking server did not accept the spans');
        expect(message).toContain(`"${s3Location}" failed (Error: AccessDenied: Access Denied)`);
      });
    });

    // As in Python, only TRACKING_STORE turns the artifact write off.
    it.each(['ARTIFACT_REPO', 'ARCHIVE_REPO'])(
      'still uploads when the spans location is %s',
      async (spansLocation) => {
        client.createTrace.mockImplementation((info) =>
          Promise.resolve({
            ...info,
            tags: {
              'mlflow.artifactLocation': s3Location,
              'mlflow.trace.spansLocation': spansLocation,
            },
          }),
        );

        exporter.export([makeRootSpan()], () => {});
        await exporter.forceFlush();

        expect(client.uploadTraceData).toHaveBeenCalledTimes(1);
        expect(client.exportOtlpSpans).toHaveBeenCalledTimes(1);
        expect(errorSpy).not.toHaveBeenCalled();
      },
    );
  });

  it.each(['mlflow-artifacts:/1/traces/tr-abc/artifacts', '/tmp/mlruns/1/traces/tr-abc/artifacts'])(
    'uploads the artifact for writable location %s',
    async (location) => {
      client.createTrace.mockImplementation((info) =>
        Promise.resolve({ ...info, tags: { 'mlflow.artifactLocation': location } }),
      );
      mockedSerialize.mockReturnValue(new Uint8Array([1]));

      exporter.export([makeRootSpan()], () => {});
      await exporter.forceFlush();

      expect(client.uploadTraceData).toHaveBeenCalledTimes(1);
      expect(client.exportOtlpSpans).toHaveBeenCalledTimes(1);
    },
  );
});
