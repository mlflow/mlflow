import { ReadableSpan as OTelReadableSpan } from '@opentelemetry/sdk-trace-base';
import { ProtobufTraceSerializer } from '@opentelemetry/otlp-transformer';
import { isDatabricksUri } from '../auth';
import { MlflowHttpError } from '../clients/utils';
import { MAX_OTLP_REQUEST_BYTES } from '../core/constants';
import { isJsonEncodedAttribute } from '../core/entities/span';
import { withoutRemoteParent } from '../core/utils';

/**
 * Decode JSON-encoded attribute values that hold a primitive (string, number,
 * boolean, or null). The server JSON-encodes every OTLP attribute value once and
 * strips that layer again only for strings, objects, and arrays, so an encoded
 * primitive such as `setOutputs(2)` would otherwise read back as `"2"`. Quoted
 * strings are decoded for every attribute, but numbers, booleans, and null only
 * for attributes that MLflow JSON-encoded, so raw OTel string attributes such as
 * `'12345'` keep their type. Objects and arrays stay JSON strings, as do strings
 * whose content is itself a JSON string, object, or array (the server would strip
 * a second layer from those, so `setOutputs('{"a":1}')` would read back as an
 * object). Integers outside the safe integer range stay strings so they are not
 * wrapped as int64, and values that are not valid JSON are sent as-is.
 */
function decodeMlflowSpanAttributes(span: OTelReadableSpan): Record<string, unknown> {
  const decoded: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(span.attributes)) {
    decoded[key] =
      typeof value === 'string' && (value.startsWith('"') || isJsonEncodedAttribute(span, key))
        ? decodePrimitive(value)
        : value;
  }
  return decoded;
}

function decodePrimitive(value: string): unknown {
  if (value.startsWith('{') || value.startsWith('[')) {
    return value;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(value);
  } catch {
    return value;
  }
  if (typeof parsed === 'string') {
    return holdsJsonStringObjectOrArray(parsed) ? value : parsed;
  }
  // OTLP encodes integers as int64, so integers beyond the safe range would be
  // silently wrapped. Keep them as strings instead.
  if (typeof parsed === 'number' && Number.isInteger(parsed) && !Number.isSafeInteger(parsed)) {
    return value;
  }
  return parsed == null || typeof parsed !== 'object' ? parsed : value;
}

// Mirrors the check in the server's `strip_otlp_double_encoding`.
function holdsJsonStringObjectOrArray(value: string): boolean {
  try {
    const parsed: unknown = JSON.parse(value);
    return typeof parsed === 'string' || (parsed != null && typeof parsed === 'object');
  } catch {
    return false;
  }
}

/**
 * Return a view of `span` whose `attributes` are decoded (see
 * {@link decodeMlflowSpanAttributes}) while every other property/method is
 * delegated to the original span untouched.
 */
function spanWithDecodedAttributes(span: OTelReadableSpan): OTelReadableSpan {
  const decoded = decodeMlflowSpanAttributes(span);
  return new Proxy(span, {
    get(target, prop) {
      if (prop === 'attributes') {
        return decoded;
      }
      const value: unknown = Reflect.get(target, prop);
      return typeof value === 'function' ? (value.bind(target) as unknown) : value;
    },
  });
}

/**
 * Whether the tracking store at `trackingUri` accepts OTLP spans through the
 * OSS `/v1/traces` endpoint. Databricks tracking servers only support logging
 * spans to a Unity Catalog table, so span ingestion must be skipped for
 * `databricks` / `databricks://...` URIs (mirrors the Python exporter).
 */
export function supportsOtlpSpanIngestion(trackingUri: string): boolean {
  return !isDatabricksUri(trackingUri);
}

/**
 * Whether `err` means the tracking server does not implement OTLP span
 * ingestion at all, as opposed to rejecting this one request. Callers latch on
 * it so they stop POSTing (and warning) for every trace.
 *
 * - 405 / 501: the route exists but the backing store cannot log spans (e.g. a
 *   FileStore-backed server).
 * - 404 without an MLflow `error_code`: the server has no `/v1/traces` route.
 *   The route itself also maps MLflow errors to their HTTP status, so a 404
 *   that carries an `error_code` (e.g. `RESOURCE_DOES_NOT_EXIST`) is about this
 *   request only and must not disable ingestion.
 */
export function isSpanIngestionUnsupportedError(err: unknown): err is MlflowHttpError {
  if (!(err instanceof MlflowHttpError)) {
    return false;
  }
  if (err.status === 405 || err.status === 501) {
    return true;
  }
  return err.status === 404 && err.errorCode === undefined;
}

/**
 * Serialize live OTel spans into an OTLP `ExportTraceServiceRequest`
 * protobuf, ready for POSTing to the tracking store's span-ingestion
 * endpoint. Returns `undefined` when the destination does not support OTLP
 * span ingestion or nothing can be serialized.
 */
export function serializeSpansToOtlpBytes(
  spans: OTelReadableSpan[],
  trackingUri: string,
): Uint8Array | undefined {
  if (!supportsOtlpSpanIngestion(trackingUri)) {
    return undefined;
  }
  const serializable = spans.filter((s) => s?.resource != null && s?.instrumentationScope != null);
  if (serializable.length === 0) {
    return undefined;
  }
  try {
    const bytes = ProtobufTraceSerializer.serializeRequest(
      serializable.map((s) => withoutRemoteParent(spanWithDecodedAttributes(s))),
    );
    if (!bytes || bytes.length === 0) {
      return undefined;
    }
    return bytes;
  } catch (err) {
    console.warn(
      '[mlflow] Failed to serialize spans to OTLP protobuf; ' +
        'spans will not appear in DB-backed span metrics.',
      err,
    );
    return undefined;
  }
}

/**
 * {@link serializeSpansToOtlpBytes} wrapped as base64, for storing on a
 * WAL record.
 */
export function serializeSpansToOtlpBase64(
  spans: OTelReadableSpan[],
  trackingUri: string,
): string | undefined {
  const bytes = serializeSpansToOtlpBytes(spans, trackingUri);
  return bytes ? Buffer.from(bytes).toString('base64') : undefined;
}

/**
 * Best-effort send of serialized spans to the tracking store. Skips when the
 * destination does not support OTLP span ingestion, when there is no payload,
 * or when the payload exceeds {@link MAX_OTLP_REQUEST_BYTES}. Returns `true`
 * when `send` was invoked.
 */
export async function sendOtlpSpansIfSupported(
  trackingUri: string,
  experimentId: string,
  bytes: Uint8Array | undefined,
  send: (experimentId: string, bytes: Uint8Array) => Promise<void>,
  context: string,
  warn: (message: string) => void = console.warn,
): Promise<boolean> {
  if (!bytes || !supportsOtlpSpanIngestion(trackingUri)) {
    return false;
  }
  if (bytes.length > MAX_OTLP_REQUEST_BYTES) {
    warn(
      `[mlflow] OTLP span payload for ${context} is ${bytes.length} bytes, exceeding the ` +
        `${MAX_OTLP_REQUEST_BYTES}-byte request limit; skipping span ingestion ` +
        '(spans remain in the trace artifact only).',
    );
    return false;
  }
  await send(experimentId, bytes);
  return true;
}
